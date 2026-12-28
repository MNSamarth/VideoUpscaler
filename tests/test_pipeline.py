"""Regression checks for temporal cleanup and packet-preserving rendering."""

import shutil
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import cv2
import numpy as np
import torch

from anime4k_clip import shader_chain
from pipeline.adaptive import analyze_shots
from pipeline.deconvolution import deconvolve_luminance
from pipeline.playback_model import PlaybackModel, export_shader
from pipeline.portrait import blur_background, estimate_defocus, estimate_flames, read_graphic_mask
from pipeline.postprocess import (
    FramePostprocessor, compute_target_dimensions, merge_cinematic_detail,
    multiscale_luma_correction, temporal_cleanup, vivid_finish, vivid_rgb24,
)
from pipeline.realbasicvsr import _BasicVSR
from pipeline.resources import detect_hardware_profile, write_render_telemetry
from pipeline.temporal_windows import TemporalWindows
from pipeline.timed_video import render_video
from interpolate_clip import restore_original_frames
from upscale_clip import ANIMATION_WEIGHTS, DEFAULT_MODEL, LIVE_ACTION_WEIGHTS, animation_target_height, parse_args


def media_timeline(path):
    with av.open(str(path)) as container:
        video = [(frame.pts * frame.time_base) for frame in container.decode(video=0)]
    with av.open(str(path)) as container:
        audio = [(packet.pts * packet.time_base, bytes(packet))
                 for packet in container.demux(audio=0) if packet.pts is not None]
    return video, audio


class RestorationTests(unittest.TestCase):
    def test_playback_model_starts_as_bilinear_and_exports_a_twofold_shader(self):
        model = PlaybackModel()
        luma = torch.linspace(0, 1, 48).reshape(1, 1, 6, 8)
        expected = torch.nn.functional.interpolate(luma, scale_factor=2, mode="bilinear", align_corners=False)
        torch.testing.assert_close(model(luma), expected)
        self.assertEqual(sum(weight.numel() for weight in model.parameters()), 956)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "model.glsl")
            export_shader(model, path)
            shader = path.read_text(encoding="ascii")
        self.assertEqual(shader.count("//!HOOK LUMA"), 6)
        self.assertIn("//!WIDTH HOOKED.w 2 *", shader)
        self.assertIn("//!HEIGHT HOOKED.h 2 *", shader)

    def test_anime4k_a_plus_a_repeats_restore_and_keeps_line_effects_optional(self):
        normal = shader_chain("a+a", False, False)
        self.assertEqual(normal[:4], [
            "Anime4K_Clamp_Highlights.glsl", "Anime4K_Restore_CNN_M.glsl",
            "Anime4K_Upscale_CNN_x2_M.glsl", "Anime4K_Restore_CNN_M.glsl",
        ])
        self.assertEqual(shader_chain("a+a", True, True)[1:3], [
            "Anime4K_Darken_HQ.glsl", "Anime4K_Thin_HQ.glsl",
        ])
        self.assertIn("Anime4K_Upscale_Denoise_CNN_x2_M.glsl", shader_chain("c+a", False, False))

    def test_anime4k_custom_ul_chain_preserves_order_and_repeated_stages(self):
        stages = ["clamp-highlights", "restore:ul", "upscale:ul", "restore:ul", "auto-downscale", "upscale:ul", "denoise"]
        self.assertEqual(shader_chain("a", False, False, stages), [
            "Anime4K_Clamp_Highlights.glsl",
            "Anime4K_Restore_CNN_UL.glsl",
            "Anime4K_Upscale_CNN_x2_UL.glsl",
            "Anime4K_Restore_CNN_UL.glsl",
            "Anime4K_AutoDownscalePre_x2.glsl",
            "Anime4K_AutoDownscalePre_x4.glsl",
            "Anime4K_Upscale_CNN_x2_UL.glsl",
            "Anime4K_Denoise_Bilateral_Mean.glsl",
        ])

    def test_interpolation_keeps_source_slots_and_holds_at_cuts_and_the_end(self):
        with tempfile.TemporaryDirectory() as directory:
            original, doubled = Path(directory, "original"), Path(directory, "doubled")
            original.mkdir()
            doubled.mkdir()
            for index in range(1, 4):
                (original / f"{index:08d}.png").write_bytes(bytes([index]))
            for index in range(1, 7):
                (doubled / f"{index:08d}.png").write_bytes(bytes([10 + index]))
            restore_original_frames(original, doubled, 3, {1, 2})
            sequence = [file.read_bytes()[0] for file in sorted(doubled.iterdir())]
        self.assertEqual(sequence, [1, 12, 2, 2, 3, 3])

    def test_rgb24_vivid_matches_the_float_grade(self):
        rgb = np.random.default_rng(31).integers(0, 256, (48, 64, 3), dtype=np.uint8)
        expected = (vivid_finish(rgb.astype(np.float32) / 255) * 255 + 0.5).astype(np.uint8)
        np.testing.assert_array_equal(vivid_rgb24(rgb), expected)

    def test_animation_default_height_increases_hd_sources_and_keeps_larger_masters(self):
        default = parse_args(["input.mp4", "--enhance", "animation"])
        explicit = parse_args(["input.mp4", "--enhance", "animation", "--target-height", "0"])
        self.assertIsNone(default.target_height)
        self.assertEqual(explicit.target_height, 0)
        self.assertEqual([animation_target_height(height) for height in (240, 720, 1078, 1440, 2304)],
                         [1080, 1440, 2156, 2160, 2304])
        self.assertEqual(compute_target_dimensions(1434, 1078, 4, animation_target_height(1078)), (2868, 2156))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is needed to check GPU area reduction")
    def test_integer_gpu_area_reduction_matches_cpu_area_resize(self):
        prediction = torch.rand((1, 3, 64, 96), generator=torch.Generator().manual_seed(31))
        source = np.zeros((16, 24, 3), np.uint8)
        postprocess = FramePostprocessor(4, 48, 32, grain_strength=0)
        cpu = postprocess.render(source, prediction)
        gpu = postprocess.render(source, prediction.cuda())
        np.testing.assert_allclose(gpu, cpu, atol=1)

    def test_adaptive_analysis_ignores_a_flash_between_different_shots(self):
        class CenterMatte:
            def reset(self):
                pass

            def matte(self, rgb):
                alpha = np.zeros(rgb.shape[:2], np.float32)
                alpha[:, 22:42] = 1
                return alpha

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "flash.mp4")
            with av.open(str(source), "w") as clip:
                video = clip.add_stream("libx264", rate=30)
                video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
                video.options = {"crf": "0", "preset": "ultrafast"}
                for index in range(15):
                    color = (33, 42, 58) if index < 6 else (245, 150, 39)
                    if index == 6:
                        color = (250, 250, 250)
                    rgb = np.full((48, 64, 3), color, dtype=np.uint8)
                    rgb[:, 22:42] = (70, 75, 82) if index != 6 else color
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = index
                    for packet in video.encode(frame):
                        clip.mux(packet)
                for packet in video.encode():
                    clip.mux(packet)

            analysis = analyze_shots(source, Fraction(0), None, CenterMatte())
        self.assertEqual(analysis.flashes, {6})
        self.assertEqual([shot.first_frame for shot in analysis.shots], [0, 7])
        self.assertGreater(analysis.shots[0].fill, 0)
        self.assertEqual(analysis.shots[0].fire, 0)
        self.assertGreater(analysis.shots[1].fire, 0.5)

    def test_definition_profiles_use_separate_models_and_skip_extra_processing(self):
        animation = parse_args(["input.mp4", "--enhance", "animation"])
        live_action = parse_args(["input.mp4", "--enhance", "live-action"])
        hd_detail = parse_args(["input.mp4", "--enhance", "hd-detail"])
        standard = parse_args(["input.mp4"])
        self.assertEqual((animation.model, animation.ai_strength), (ANIMATION_WEIGHTS, 1.0))
        self.assertEqual((live_action.model, live_action.denoise_strength), (LIVE_ACTION_WEIGHTS, 0.25))
        for profile in (animation, live_action):
            self.assertEqual((profile.temporal, profile.shadow_lift, profile.detail, profile.grain), (0, 0, 0, 0))
        self.assertEqual((hd_detail.target_height, hd_detail.temporal, hd_detail.shadow_lift, hd_detail.detail),
                         (0, 0, 0, 0.9))
        self.assertEqual((standard.model, standard.temporal), (DEFAULT_MODEL, 0.6))

    def test_denoise_strength_requires_live_action_and_a_unit_interval(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["input.mp4", "--enhance", "animation", "--denoise-strength", "0.5"])
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["input.mp4", "--enhance", "live-action", "--denoise-strength", "1.5"])

    def test_multiscale_detail_strengthens_existing_edge_within_source_range(self):
        luma = np.full((24, 64), 0.25, dtype=np.float32)
        luma[:, 32:] = 0.65
        soft = cv2.GaussianBlur(luma, (0, 0), 1.1)
        detailed = soft + multiscale_luma_correction(soft, 0.9)
        self.assertGreater(detailed[12, 32] - detailed[12, 31], soft[12, 32] - soft[12, 31])
        self.assertGreaterEqual(detailed.min(), soft.min())
        self.assertLessEqual(detailed.max(), soft.max())
        np.testing.assert_array_equal(detailed[:, :20], soft[:, :20])

    def test_temporal_cleanup_protects_moving_edges_and_hard_cuts(self):
        center = np.full((32, 32, 3), 50, dtype=np.uint8)
        neighbor = np.full_like(center, 55)
        neighbor[12:16, 12:16] = 210
        cut = np.full_like(center, 255)
        output = temporal_cleanup(center, (neighbor, cut), 1.0)
        self.assertGreater(output[0, 0, 0], 50)
        np.testing.assert_array_equal(output[10:18, 10:18], center[10:18, 10:18])

    def test_display_aspect_and_even_dimensions(self):
        self.assertEqual(compute_target_dimensions(852, 480, 4, 1080), (1916, 1080))
        self.assertEqual(compute_target_dimensions(720, 480, 1, 1080, Fraction(8, 9)), (1440, 1080))
        self.assertEqual(compute_target_dimensions(15, 9, 1, 0), (16, 10))

    def test_focus_correction_sharpens_an_edge_and_preserves_its_range(self):
        reference = np.full((32, 64, 3), 35, dtype=np.uint8)
        reference[:, 32:] = 220
        blurred = cv2.GaussianBlur(reference, (0, 0), 0.9)
        result = deconvolve_luminance(blurred, 0.9)
        self.assertGreaterEqual(result.min(), reference.min())
        self.assertLessEqual(result.max(), reference.max())
        self.assertLess(
            np.abs(result.astype(float) - reference).mean(),
            np.abs(blurred.astype(float) - reference).mean(),
        )

    def test_portrait_blur_preserves_subject_and_does_not_bleed_its_color(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, ::2, 2] = 255
        frame[:, 24:40] = [255, 0, 0]
        alpha = np.zeros(frame.shape[:2], dtype=np.float32)
        alpha[:, 24:40] = 1
        output = blur_background(frame, alpha, 10)
        np.testing.assert_array_equal(output[:, 24:40], frame[:, 24:40])
        np.testing.assert_array_equal(output[:, :24, 0], 0)
        self.assertLess(output[:, :14, 2].std(), frame[:, :14, 2].std())

    def test_defocus_gate_distinguishes_soft_and_sharp_edges(self):
        sharp = np.full((96, 128, 3), 0.14, dtype=np.float32)
        sharp[:, 64:] = 0.82
        defocused = cv2.GaussianBlur(sharp, (0, 0), 7)
        mixed = np.concatenate((sharp, defocused), axis=1)
        mask = estimate_defocus(mixed)
        self.assertLess(float(mask[24:72, 58:70].mean()), 0.2)
        self.assertGreater(float(mask[24:72, 186:198].mean()), 0.7)

    def test_portrait_blur_respects_the_defocus_gate(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[:, ::2, :] = 255
        gate = np.ones(frame.shape[:2], dtype=np.float32)
        gate[:, 32:] = 0
        output = blur_background(frame, np.zeros_like(gate), 7, gate)
        np.testing.assert_array_equal(output[:, 32:], frame[:, 32:])
        self.assertLess(output[:, :26].std(), frame[:, :26].std())

    def test_flame_gate_protects_warm_light_outside_the_subject(self):
        image = np.full((64, 96, 3), (0.10, 0.25, 0.55), dtype=np.float32)
        image[:, :40] = (0.98, 0.53, 0.08)
        subject = np.zeros(image.shape[:2], dtype=np.float32)
        subject[:, 12:26] = 1
        flames, protect = estimate_flames(image, subject)
        self.assertGreater(float(flames[32, 33]), 0.75)
        self.assertLess(float(flames[32, 19]), 0.05)
        self.assertGreater(float(protect[32, 42]), 0.30)
        self.assertEqual(float(protect[32, 80]), 0)

    def test_portrait_graphic_mask_isolates_the_strokes(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "overlay.mp4")
            with av.open(str(source), "w") as clip:
                video = clip.add_stream("libx264", rate=20)
                video.width, video.height, video.pix_fmt = 96, 64, "yuv420p"
                video.options = {"crf": "0", "preset": "ultrafast"}
                for i in range(12):
                    rgb = np.full((64, 96, 3), 28 + 4 * i, dtype=np.uint8)
                    rgb[24:42, 32:36] = 224
                    rgb[30:34, 27:41] = 224
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = i
                    for packet in video.encode(frame):
                        clip.mux(packet)
                for packet in video.encode():
                    clip.mux(packet)
            matte = read_graphic_mask(source, Fraction(0), Fraction(3, 5), [[12, 12, 50, 44]])
            self.assertIsNotNone(matte)
            self.assertGreater(matte[31, 34], 0.95)
            self.assertLess(matte[18, 18], 0.01)

    @torch.inference_mode()
    def test_striped_reconstruction_matches_full_reconstruction(self):
        model = _BasicVSR().eval()
        random = torch.Generator().manual_seed(17)
        frame = torch.rand((1, 3, 15, 13), generator=random)
        forward = torch.rand((1, 64, 15, 13), generator=random)
        backward = torch.rand((1, 64, 15, 13), generator=random)
        expected = model._reconstruct(frame, forward, backward)
        model.reconstruction_rows = 4
        actual = model._reconstruct_frame(frame, forward, backward)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_cinematic_finish_preserves_neutral_black_and_white(self):
        gradient = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
        gradient = np.repeat(gradient, 32, axis=0)
        processor = FramePostprocessor(1, 256, 32, grain_strength=0, cinematic=True)
        result = processor.render(gradient)
        np.testing.assert_array_equal(result[:, 0], 0)
        np.testing.assert_array_equal(result[:, -1], 255)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        self.assertGreater(result[16, 128, 0], gradient[16, 128, 0])

    def test_vivid_finish_boosts_contrast_and_keeps_highlight_steps_neutral(self):
        levels = np.array([0, 0.15, 0.55, 0.9, 0.95, 1], dtype=np.float32)
        gray = np.repeat(levels[None, :, None], 3, axis=2)
        result = vivid_finish(gray)
        np.testing.assert_array_equal(result[:, :, 0], result[:, :, 1])
        np.testing.assert_array_equal(result[:, :, 1], result[:, :, 2])
        self.assertEqual(result[0, 0, 0], 0)
        self.assertEqual(result[0, -1, 0], 1)
        self.assertTrue(np.all(np.diff(result[0, :, 0]) > 0))
        self.assertGreater(result[0, 2, 0] - result[0, 1, 0], levels[2] - levels[1])

    def test_vivid_finish_expands_muted_color_without_shifting_hue(self):
        colors = np.array([[[0.52, 0.39, 0.31], [1, 0.89, 0.56]]], dtype=np.float32)
        result = vivid_finish(colors)
        self.assertGreater(np.ptp(result[0, 0]), np.ptp(colors[0, 0]))
        self.assertTrue(np.all((result >= 0) & (result <= 1)))
        expected_hue = (colors[:, :, 0] - colors[:, :, 1]) / np.ptp(colors, axis=2)
        graded_hue = (result[:, :, 0] - result[:, :, 1]) / np.ptp(result, axis=2)
        np.testing.assert_allclose(graded_hue, expected_hue, atol=1e-6)

    def test_cinematic_merge_rejects_edges_with_no_source_detail(self):
        source = np.full((32, 32, 3), 0.5, dtype=np.float32)
        checker = np.indices(source.shape[:2]).sum(axis=0) % 2
        prediction = source + (0.3 * (checker - 0.5)).astype(np.float32)[:, :, None]
        result = merge_cinematic_detail(source, prediction, 1)
        np.testing.assert_allclose(result, source, atol=0.002)

    def test_temporal_windows_keep_context_within_a_shot(self):
        windows_seen = []

        def process(frames, keep):
            windows_seen.append(([int(frame[0, 0, 0]) for frame in frames], list(keep)))
            return [frames[i] for i in keep]

        processor = TemporalWindows(process, window=3, context=1)
        levels = [0, 1, 2, 3, 4, 220, 221, 222, 223]
        results = []
        for i, level in enumerate(levels):
            image = np.full((16, 16, 3), level, dtype=np.uint8)
            results.extend(processor.push(image, Fraction(i, 30)))
        results.extend(processor.finish())
        self.assertEqual([int(frame[0, 0, 0]) for frame, _ in results], levels)
        self.assertEqual([pts for _, pts in results], [Fraction(i, 30) for i in range(len(levels))])
        self.assertEqual(windows_seen, [
            ([0, 1, 2, 3], [0, 1, 2]),
            ([2, 3, 4], [1, 2]),
            ([220, 221, 222, 223], [0, 1, 2]),
            ([222, 223], [1]),
        ])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is needed to generate the fixture")
    def test_variable_video_timing_and_audio_survive_render(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "source.mp4")
            output = Path(directory, "restored.mp4")
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=64x48:rate=25:duration=0.8",
                "-itsoffset", "0.04", "-f", "lavfi",
                "-i", "sine=frequency=1000:sample_rate=48000:duration=0.8",
                "-vf", r"select=not(between(n\,3\,5))", "-fps_mode", "vfr",
                "-c:v", "libx264", "-c:a", "aac", str(source),
            ], check=True)

            source_video, source_audio = media_timeline(source)
            for temporal_model in (False, True):
                with self.subTest(temporal_model=temporal_model):
                    def make_windows(width, height):
                        return TemporalWindows(lambda frames, keep: [frames[i] for i in keep], 4, 2)

                    frame_count = render_video(
                        source, output, None if temporal_model else lambda width, height: lambda frame: frame,
                        scale=1, target_height=0, start=Fraction(0), duration=None,
                        temporal=0, crf=17, preset="ultrafast", overwrite=True,
                        make_windows=make_windows if temporal_model else None,
                    )
                    output_video, output_audio = media_timeline(output)
                    self.assertEqual(frame_count, 17)
                    self.assertEqual(output_video, source_video)
                    self.assertEqual(output_audio, source_audio)

    def test_hardware_profile_and_telemetry_heartbeat(self):
        profile = detect_hardware_profile()
        self.assertGreaterEqual(profile.cpu_threads, 1)
        self.assertGreaterEqual(profile.opencv_threads, 2)
        self.assertLessEqual(profile.opencv_threads, 8)
        self.assertIn(profile.recommended_tile_fp16, (256, 384, 512))
        with tempfile.TemporaryDirectory() as directory:
            telemetry_file = Path(directory, "telemetry.json")
            write_render_telemetry({"active": True, "fps": 12.5}, telemetry_file)
            self.assertIn('"fps": 12.5', telemetry_file.read_text(encoding="utf-8"))
