# MiniMax H3 Ref2VA reference image resolution

This experiment varies the short edge used to encode two still image references. The output stays at 832×480 and 73 frames at 24 fps, with stereo audio and 30 scheduler points. The portrait is the subject reference and the street photograph is the scene reference. Both images and the prompt come from the [reference-to-video client test](../../tests/client/api/reference_to_video.mjs).

## RTX 5090 results, December 2, 2026

| Reference short edge | Seed 42 (s) | Seed 43 (s) | Seed 44 (s) | Median total (s) | Median Stage 2 (s) | Time reduction | Peak PyTorch allocated (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 919.676 | 1128.658 | 1125.756 | 1125.756 | 1032.858 | baseline | 32,755 |
| 1024 | 136.417 | 134.187 | 135.241 | 135.241 | 113.182 | 88.0% | 27,750 |
| 512 | 92.800 | 92.313 | 95.172 | 92.800 | 71.878 | 91.8% | 26,500 |

All nine warm-process measurements ran on one RTX 5090 under Windows WDDM with PyTorch 2.8.0+cu128, Diffusers 0.43.0, Transformers 5.23.0, the pruned FP8 Ref2VA DiT and INT8 Qwen3-VL encoder. The 2048 px case reached 35,674 MiB reserved by PyTorch on a device reporting 32,606 MiB. The highest sampled whole-device usage was 32,156 MiB. Device allocations can exceed physical residency under WDDM. Memory pressure and the shorter reference sequence both matter when interpreting the 8.32× median speedup at 1024 px on this system. Other devices, drivers, prompts and reference counts need their own measurements.

### Request-aware memory planning on the same RTX 5090

We repeated seed 42 with the same references, prompt, checkpoints and six-point warm-up. The original policy chose a fixed number of resident Qwen layers and DiT blocks for this GPU. The new policy uses the processed input shapes and available device memory for each stage.

| Short edge | Policy | Qwen layers resident | DiT blocks resident | Total (s) | Stage 2 (s) | Peak allocated (MiB) | Peak reserved (MiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | Original | 48/51 | 50/50 | 919.676 | 856.890 | 32,755 | 35,674 |
| 2048 | Request-aware | 39/51 | 39/50 | 374.643 | 348.291 | 28,545 | 31,464 |
| 1024 | Original | 48/51 | 50/50 | 136.417 | 113.182 | 27,750 | 34,018 |
| 1024 | Request-aware | 51/51 | 50/50 | 135.619 | 113.710 | 27,778 | 28,522 |

At 2048 px, total time fell by 59.3% and peak reserved memory fell below the device's 32,606 MiB capacity. Qwen conditioning set the new 28,545 MiB allocation peak, while denoising peaked at 22,155 MiB. At 1024 px, total times differed by 0.8 s and peak reserved memory fell by 5,496 MiB. These are single runs per setting on one Windows GPU. After warm-up CUDA reported zero free MiB at the start of both original cases and about 30 GiB before each new case. The measurements include this difference in memory pressure.

We also checked the FL2VA text-to-video route with one prompt, seed 42, six scheduler points and no reference media. At 832×480, increasing the output from 39 to 124 frames raised the packed sequence from 4,827 to 14,861 rows and the estimated workspace from 5.47 to 8.54 GiB. All 50 denoiser blocks fit in both cases. At 1344×768 and 124 frames the estimate rose to 15.51 GiB for 37,727 rows. The runner kept 34 blocks on the GPU, streamed 16 and released the transformer before decoding. FFprobe confirmed the requested aligned frame counts and stereo audio in all three MP4s.

Each new MP4 matched the SHA-256 of the corresponding original file. The hashes were `26769e7fce60c3fd99b0dedd8e609b38441c7b041629e21ba4848fd935741229` at 2048 px and `a8a76db0d7840c7492e9496cd979bd01f90ed6bb9611e64dfbdc326c55e18da1` at 1024 px. FFprobe counted 73 H.264 frames at 832×480 and 24 fps with 32 kHz stereo AAC in all four files.

To reproduce the request-aware measurements, use the production code at `a7afdb0` and a fresh output directory. The measured process started before that commit, so its JSON records show the preceding HEAD, `a4d4405`.

```powershell
$env:OPENFAL_PIN_SWAP = '0'
python -m benchmark.bench_minimax_reference --profile single_5090_32gb --edges 2048 1024 --seeds 42 --warmup-steps 6 --output-dir outputs/h3-request-memory-final
```

## Output review

| Seed | Observations at matched timestamps |
| ---: | --- |
| 42 | Both 2048 and 1024 keep the blue-shirted walker in the shot. At 1024 the tabby and poodle approach the foreground together. At 512 the walker enters late and leaves before the last second, shifting the shot to the animals. |
| 43 | All three retain the sunset street and the walk. At 2048 the cat is still visible in the last frame. At both lower resolutions the animals are out of view by around 1.5 s. |
| 44 | The white dog and tabby cross the cobbles in all three. At 2048 the walker turns and shows his face in the last second. At 1024 only a sliver of cheek is visible. At 512 the wider shot shows him from behind. |

All nine MP4s decoded to 73 H.264 frames at 24 fps and contained non-silent 32 kHz stereo AAC, with no full-scale sample peaks. At 1024 px, per-channel RMS levels rose by 5.8–8.8 dB relative to the corresponding 2048 px clips. At 512 px the increases were 5.5–9.6 dB. Listening quality and audiovisual alignment have not been rated. The contact sheets, side-by-side motion previews, WAVs and per-channel measurements are generated by the commands below.

In the additional frontal shot, both 2048 and 1024 kept the portrait's dark forehead curl, eyebrows, short facial hair and blue collar consistent as the subject smiled. The face stayed centered and sharp at five matched times over three seconds. This check covers one fictional portrait, seed and prompt.

**Decision.** Expose 1024 px as an opt-in for still images on Ref2VA routes and retain the 2048 px default. The measured time savings and consistent portrait detail in the frontal check support that choice. The street comparison shows that shot composition, animal motion and sound levels can change. Keep the 512 px setting in the experiment harness because losing the main subject during seed 42 materially reduced adherence to the prompt.

An end-to-end API check uploaded both references, submitted the 1024 px seed-42 street request to `/queue/fal-ai/minimax/h3/reference-to-video`, polled for completion and fetched the returned MP4. Its SHA-256 matched the direct runner's seed-42, 1024 px benchmark file. Submitting 512 px returned HTTP 422 before enqueueing a job.

## Method

The benchmark runs the real PyTorch Ref2VA runner against local weights. One unmeasured 2048 px run with six scheduler points warms the pipeline at full output dimensions. All nine measured runs use 30 points and seeds 42, 43 and 44. Each seed uses all three resolutions, with the starting resolution rotated to balance run order. Total time starts at the runner call and ends when the MP4 has been encoded and the device has synchronized. Stage 2 measures the denoising stage including device staging. CUDA allocator peaks are process-specific. The sampled `nvidia-smi` peak includes other activity on the device.

An initial shared-GPU warm-up was interrupted, and an early dedicated-GPU run failed while writing intermediate PNGs to the Windows temp directory. The reported nine cases ran after those attempts, with the GPU available, intermediate frames on the output volume and the same pinning setting for every resolution.

The adoption criterion is at least 20% lower median total time relative to 2048 px, with reference fidelity, motion and audio checked across all three seeds. The timing reduction is `1 − median(candidate) / median(2048)` over the three measured runs per resolution. The highest resolution satisfying both criteria is the candidate for an optional API setting. The existing default is 2048 px.

The Ref2VA preprocessing block produced the following reference sizes on the original 1254×1254 portrait and 1344×768 street image. The output canvas and frame count stayed fixed in all three cases.

| Short edge | Portrait | Street | Combined input pixels |
| ---: | --- | --- | ---: |
| 2048 | 2048×2048 | 3584×2048 | 11,534,336 |
| 1024 | 1024×1024 | 1792×1024 | 2,883,584 |
| 512 | 512×512 | 896×512 | 720,896 |

The street prompt can show the person from behind, which makes facial fidelity difficult to judge. A separate paired quality check uses seed 42 and the same two references, geometry and scheduler with a frontal close-up prompt. Its times are excluded from the latency medians.

## Reproduce

For the original nine-run experiment, use commit `fd03340`, the inference dependencies, local Ref2VA weights and a free RTX 5090. That policy kept all 50 DiT blocks on the GPU during denoising. The measured configuration uses `OPENFAL_PIN_SWAP=0` to limit Windows commit usage during stage transitions. The benchmark stages temporary encoder frames on the output drive. Each completed seed and resolution produces an MP4 and a JSON timing record. Rerunning the command resumes matching completed cases.

```powershell
$env:OPENFAL_PIN_SWAP = '0'
python -m benchmark.bench_minimax_reference --profile single_5090_32gb --warmup-steps 6 --output-dir outputs/bench_minimax_reference_5090
```

To inspect a pair at the same seed, run the following command with FFmpeg and FFprobe available. The output directory contains reference and sample frames, a synchronized motion preview, individual audio tracks and a media inspection report.

```shell
python -m benchmark.inspect_minimax_reference outputs/bench_minimax_reference_5090/seed-42-edge-2048.mp4 outputs/bench_minimax_reference_5090/seed-42-edge-1024.mp4 --reference tests/client/samples/sample_portrait_photo.png --reference tests/client/samples/sample_street_photo.png --output-dir outputs/bench_minimax_reference_5090/quality-42-1024
```

For the frontal check, use a separate output directory with `--seeds 42 --edges 2048 1024 --no-warmup` and pass the following text to `--prompt`.

> A continuous frontal, eye-level tracking shot of the man in &lt;Picture 1&gt; walking toward the camera on the sunset street in &lt;Picture 2&gt;. His face fills the center of the frame in a sharp head-and-shoulders close-up from the first frame to the last. He looks directly at the camera, blinks and smiles slightly. The camera tracks backward. Quiet footsteps and distant street ambience.
