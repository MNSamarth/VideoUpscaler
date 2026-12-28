"""Restore progressive SDR video with source-anchored detail and stable lighting."""

from __future__ import annotations

import argparse
import sys
import time
from fractions import Fraction
from pathlib import Path

import av

from pipeline import FramePostprocessor, TiledRestorer
from pipeline.adaptive import AdaptiveFinisher, analyze_shots
from pipeline.deconvolution import deconvolve_luminance
from pipeline.portrait import PortraitFinisher, read_graphic_mask
from pipeline.realbasicvsr import VideoRestorer
from pipeline.resources import TELEMETRY_PATH, apply_balanced_runtime, write_render_telemetry
from pipeline.temporal_windows import TemporalWindows
from pipeline.timed_video import render_video


DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "4xNomosUni_span_multijpg.safetensors"
REMASTER_WEIGHTS = DEFAULT_MODEL.with_name("RealBasicVSR-nogan.pth")
PORTRAIT_WEIGHTS = DEFAULT_MODEL.with_name("rvm_mobilenetv3_fp32.torchscript")
ANIMATION_WEIGHTS = DEFAULT_MODEL.with_name("realesr-animevideov3.pth")
LIVE_ACTION_WEIGHTS = DEFAULT_MODEL.with_name("realesr-general-x4v3.pth")
LIVE_ACTION_WEAK_DENOISE = DEFAULT_MODEL.with_name("realesr-general-wdn-x4v3.pth")
X264_PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium",
                "slow", "slower", "veryslow", "placebo")


def animation_target_height(source_height: int) -> int:
    return max(source_height, 1080, min(source_height * 2, 2160))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source video")
    parser.add_argument("output", type=Path, nargs="?", help="Output MP4, MOV, or MKV (default: INPUT_restored.mp4)")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Spandrel weights (default: NomosUni SPAN)")
    models.add_argument("--no-model", action="store_true", help="Use only source-based cleanup, resizing, and lighting")
    models.add_argument("--remaster", action="store_true", help="Use multi-frame RealBasicVSR for compressed or soft footage")
    models.add_argument("--portrait", action="store_true",
                        help="Sharpen the human subject gently and add lens blur to the background")
    models.add_argument("--deconvolve", metavar="SIGMA", type=float,
                        help="Correct mild focus blur at the source resolution with an assumed blur width in pixels")
    models.add_argument("--enhance", choices=("animation", "live-action", "hd-detail", "adaptive"),
                        help="Clean animation lines, restore compressed video, refine HD detail, or analyze live-action shots")
    parser.add_argument("--denoise-strength", type=float,
                        help="Live-action model denoising, from 0 (weak) to 1 (strong), default 0.25")
    parser.add_argument("--window", type=int, default=8, help="Frames emitted per RealBasicVSR window (default: 8)")
    parser.add_argument("--bokeh", type=int, help="Portrait background blur radius in source pixels (default: 28)")
    parser.add_argument("--flame-detail", type=float, default=0,
                        help="Lift recorded flame texture and midtones in portrait mode, 0 to 1")
    parser.add_argument("--protect-box", type=int, nargs=4, action="append", default=[],
                        metavar=("X", "Y", "WIDTH", "HEIGHT"),
                        help="Protect a graphic in portrait mode, using a box in source pixels")
    parser.add_argument("--finish", choices=("original", "cinematic", "vivid"),
                        help="Use the source tonal balance, a cinematic finish, or richer SDR color and contrast")
    parser.add_argument("--tile", type=int, help="Inference tile size in source pixels (default: 384, automatic in remaster mode)")
    parser.add_argument("--tile-pad", type=int, help="Inference context per tile edge (default: 24, or 32 in remaster mode)")
    parser.add_argument("--target-height", type=int,
                        help="Output height (default: 1080), 0 for full model scale. Animation defaults to 2× height "
                             "between 1080 and 2160, keeping taller sources. Portrait, HD detail, and adaptive keep native size.")
    parser.add_argument("--ai-strength", type=float,
                        help="Model contribution, 0 to 1 (default: 0.55, 0.75 for live action, 1 for animation or remaster)")
    parser.add_argument("--temporal", type=float, help="Still-area cleanup, 0 to 1, for the single-frame and source-only modes (default: 0.6)")
    parser.add_argument("--shadow-lift", type=float, help="Peak SDR shadow adjustment, -0.10 to 0.10 (default: 0.035, or 0 in remaster mode)")
    parser.add_argument("--detail", type=float, help="Soften or sharpen luma, -1 to 1 (default: 0.15, or 0 in remaster mode)")
    parser.add_argument("--grain", type=float, default=0.0, help="Optional luma grain sigma, 0 to 0.05 (default: 0)")
    parser.add_argument("--seed", type=int, help="Random seed for optional grain")
    parser.add_argument("--start", type=Fraction, default=Fraction(0), help="Start time in seconds from the beginning of the input")
    parser.add_argument("--duration", type=Fraction, help="Time window in seconds for a preview")
    parser.add_argument("--crf", type=int, default=17, help="x264 quality factor, 0 to 51 (default: 17)")
    parser.add_argument("--preset", choices=X264_PRESETS, default="fast", help="x264 encoder preset (default: fast)")
    parser.add_argument("--device", default="auto", help="Inference device, e.g. cuda:0 or cpu (default: auto)")
    parser.add_argument("--fp32", action="store_true", help="Force full precision for model inference")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output after successful rendering")
    args = parser.parse_args(argv)
    if args.finish is None:
        args.finish = "vivid" if args.enhance == "adaptive" else "original"
    if args.denoise_strength is not None and args.enhance != "live-action":
        parser.error("--denoise-strength requires --enhance live-action")
    if args.enhance == "live-action":
        if args.denoise_strength is None:
            args.denoise_strength = 0.25
        if not 0 <= args.denoise_strength <= 1:
            parser.error("--denoise-strength must be in [0, 1]")
        args.model = LIVE_ACTION_WEIGHTS
        if args.ai_strength is None:
            args.ai_strength = 0.75
    elif args.enhance == "animation":
        args.model = ANIMATION_WEIGHTS
        if args.ai_strength is None:
            args.ai_strength = 1.0
    elif args.enhance == "hd-detail" and args.detail is None:
        args.detail = 0.9
    if args.remaster and args.temporal is not None:
        parser.error("--remaster uses motion-aligned temporal processing. Omit --temporal.")
    if not 1 <= args.window <= 32:
        parser.error("--window must be in [1, 32]")
    if args.deconvolve is not None and not 0.35 <= args.deconvolve <= 2:
        parser.error("--deconvolve must be in [0.35, 2] source pixels")
    if (args.bokeh is not None or args.protect_box or args.flame_detail) and not args.portrait:
        parser.error("--bokeh, --protect-box and --flame-detail require --portrait")
    if not 0 <= args.flame_detail <= 1:
        parser.error("--flame-detail must be in [0, 1]")
    if any(min(x, y) < 0 or min(w, h) <= 0 for x, y, w, h in args.protect_box):
        parser.error("--protect-box needs a nonnegative origin and positive dimensions")
    if args.portrait and args.temporal not in (None, 0):
        parser.error("--portrait tracks its own matte over time. Omit --temporal or use 0.")
    if args.bokeh is None:
        args.bokeh = 28
    if not 0 <= args.bokeh <= 64:
        parser.error("--bokeh must be in [0, 64] source pixels")
    if args.target_height is None and args.enhance != "animation":
        args.target_height = 0 if args.portrait or args.enhance in ("hd-detail", "adaptive") else 1080
    if args.portrait and args.detail is None:
        args.detail = 0.45
    neutral_finish = (
        args.finish != "original" or args.deconvolve is not None or args.portrait or args.enhance is not None
    )
    for name, standard, remaster in (
        ("tile", 384, 0), ("tile_pad", 24, 32), ("ai_strength", 0.55, 1.0),
        ("temporal", 0.6, 0.0), ("shadow_lift", 0.035, 0.0), ("detail", 0.15, 0.0),
    ):
        if getattr(args, name) is None:
            neutral = neutral_finish and name in {"temporal", "shadow_lift", "detail"}
            setattr(args, name, remaster if args.remaster or neutral else standard)

    for name, minimum, maximum in (
        ("ai_strength", 0, 1), ("temporal", 0, 1), ("shadow_lift", -0.1, 0.1),
        ("detail", -1, 1), ("grain", 0, 0.05), ("crf", 0, 51),
    ):
        if not minimum <= getattr(args, name) <= maximum:
            parser.error(f"--{name.replace('_', '-')} must be in [{minimum}, {maximum}]")
    if min(args.tile, args.tile_pad, args.target_height or 0, args.start) < 0:
        parser.error("--tile, --tile-pad, --target-height and --start must be nonnegative")
    if args.duration is not None and args.duration <= 0:
        parser.error("--duration must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = args.input.resolve()
    destination = (args.output or source.with_name(f"{source.stem}_restored.mp4")).resolve()
    try:
        if not source.is_file():
            raise FileNotFoundError(f"Input video not found: {source}")
        if destination.suffix.lower() not in {".mp4", ".mov", ".mkv"}:
            raise ValueError("Use an .mp4, .mov, or .mkv output path")
        if destination == source or (destination.exists() and destination.samefile(source)):
            raise ValueError("The input and output must be different files")
        if destination.exists() and not args.overwrite:
            raise FileExistsError(f"Output already exists: {destination}. Use --overwrite to replace it.")

        restorer = None
        video_restorer = None
        portrait = None
        adaptive = None
        if args.portrait:
            graphics = read_graphic_mask(source, args.start, args.duration, args.protect_box)
            portrait = PortraitFinisher(PORTRAIT_WEIGHTS, args.device, args.bokeh, args.detail,
                                        args.finish == "cinematic", graphics, args.flame_detail)
        elif args.remaster and args.ai_strength > 0:
            video_restorer = VideoRestorer(REMASTER_WEIGHTS, args.device, args.fp32, args.tile, args.tile_pad)
        elif args.enhance == "adaptive":
            matting = PortraitFinisher(PORTRAIT_WEIGHTS, args.device, 0, 0, False)
            print("Analyzing cuts, people, lighting, and warm highlights", flush=True)
            analysis = analyze_shots(source, args.start, args.duration, matting)
            adaptive = AdaptiveFinisher(matting, analysis, args.finish == "vivid")
        elif not args.no_model and args.deconvolve is None and args.enhance != "hd-detail" and args.ai_strength > 0:
            restorer = TiledRestorer(
                model_path=args.model, device=args.device, fp16=not args.fp32,
                tile_size=args.tile, tile_pad=args.tile_pad,
                weak_denoise_path=LIVE_ACTION_WEAK_DENOISE if args.enhance == "live-action" else None,
                denoise_strength=args.denoise_strength if args.enhance == "live-action" else 1.0,
            )
        active_model = video_restorer or restorer
        scale = active_model.scale if active_model else 1
        if portrait:
            print(f"Mode: portrait, {portrait.device}, background radius={args.bokeh}px", flush=True)
        elif video_restorer:
            print(f"Model: RealBasicVSR, {video_restorer.device}, window={args.window}", flush=True)
        elif restorer:
            precision = "FP16" if restorer.use_fp16 else "FP32"
            denoise = f", denoise={args.denoise_strength:g}" if args.denoise_strength is not None else ""
            print(f"Model: {args.model.name}, {restorer.device}, {precision}{denoise}", flush=True)
        elif args.deconvolve is not None:
            print(f"Mode: source-resolution focus correction, sigma={args.deconvolve:g}", flush=True)
        elif adaptive:
            print(f"Mode: adaptive finish, {len(analysis.shots)} shots, "
                  f"{len(analysis.flashes)} preserved flashes, {matting.device} matte", flush=True)
            for shot in analysis.shots[:12]:
                print(f"  {float(shot.time):.3f}s  subject fill={shot.fill:.3f}  flame detail={shot.fire:.2f}", flush=True)
            if len(analysis.shots) > 12:
                print(f"  … {len(analysis.shots) - 12} more shots", flush=True)
        elif args.enhance == "hd-detail":
            print(f"Mode: HD detail, strength={args.detail:g}", flush=True)
        else:
            print("Mode: source-based restoration", flush=True)

        started = time.perf_counter()
        processed = 0
        last_telemetry = 0.0
        hw_profile = apply_balanced_runtime()
        render_dims = {"width": 0, "height": 0}
        render_label = (
            "RealBasicVSR" if video_restorer
            else args.model.name if restorer
            else args.enhance or "source-filter"
        )

        def publish_telemetry(active: bool) -> None:
            elapsed = max(time.perf_counter() - started, 1e-6)
            write_render_telemetry({
                "active": active,
                "mode": render_label,
                "source": source.name,
                "output": destination.name,
                "width": render_dims["width"],
                "height": render_dims["height"],
                "frames": processed,
                "fps": round(processed / elapsed, 2) if processed else 0.0,
                "elapsed_s": round(elapsed, 1),
                "opencv_threads": hw_profile.opencv_threads,
                "updated_at": time.time(),
            }, TELEMETRY_PATH)

        def make_postprocessor(width, height):
            render_dims["width"] = width
            render_dims["height"] = height
            postprocess = FramePostprocessor(
                scale, width, height, ai_strength=args.ai_strength, grain_strength=args.grain,
                seed=args.seed, shadow_lift=args.shadow_lift, detail=0 if portrait else args.detail,
                cinematic=args.finish == "cinematic" and not portrait,
                multiscale_detail=args.enhance == "hd-detail",
                vivid=args.finish == "vivid" and adaptive is None,
            )
            print(f"Rendering {width}x{height}: {destination.name}", flush=True)
            publish_telemetry(True)
            return postprocess

        def record_progress(count):
            nonlocal processed, last_telemetry
            processed += count
            now = time.perf_counter()
            if now - last_telemetry >= 0.5:
                last_telemetry = now
                publish_telemetry(True)
            if processed % 30 < count or video_restorer:
                elapsed = now - started
                print(f"{processed} frames ({processed / elapsed:.2f} fps)", flush=True)

        def make_processor(width, height):
            postprocess = make_postprocessor(width, height)

            def process(frame):
                if portrait:
                    frame = portrait.process(frame)
                elif adaptive:
                    frame = adaptive.process(frame)
                elif args.deconvolve is not None:
                    frame = deconvolve_luminance(frame, args.deconvolve)
                prediction = restorer.restore_frame(frame) if restorer else None
                result = postprocess.render(frame, prediction)
                record_progress(1)
                return result

            return process

        def make_windows(width, height):
            postprocess = make_postprocessor(width, height)

            def process(frames, keep):
                predictions = video_restorer.restore(frames, keep)
                results = [postprocess.render(frames[i], result) for i, result in zip(keep, predictions)]
                record_progress(len(results))
                return results

            return TemporalWindows(process, args.window, context=3)

        try:
            frames = render_video(
                source, destination, make_processor, scale=scale,
                target_height=animation_target_height if args.target_height is None else args.target_height,
                start=args.start, duration=args.duration,
                temporal=args.temporal, crf=args.crf, preset=args.preset, overwrite=args.overwrite,
                make_windows=make_windows if video_restorer else None,
            )
        finally:
            publish_telemetry(False)
    except (ValueError, OSError, RuntimeError, av.error.FFmpegError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Render stopped.", file=sys.stderr)
        return 130

    elapsed = time.perf_counter() - started
    print(f"Saved {frames} frames in {elapsed:.1f}s ({frames / elapsed:.2f} fps) to {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
