# What to improve

Last updated 2026-12-29. Every number is marked **measured** (by us), **published** (by others, on other GPUs) or **estimate**.
When an item is done, log the before/after latency and success rate at the bottom. Faster is only better if the success rate holds.

## 1. Where the time goes

One cycle = send observation, get 10 actions, run 5 of them (0.25 s of robot motion at 20 Hz).

| Stage | Where | Time | Source |
|---|---|---|---|
| Resize both images, build the request | laptop | 1.1 ms | measured |
| Pack request / unpack reply | laptop | < 0.1 ms | measured |
| Websocket overhead, no network | laptop | 0.5 ms | measured, fake server |
| Network and SSH tunnel, 301 kB up, 0.6 kB down | link | **unknown** | about 24 ms at 100 Mbit/s, 2.4 ms at 1 Gbit/s, plus ping (estimate) |
| Model server: preprocessing + model | A30 | **~124 ms** | estimate, from `pi05_droid` measured on the same A30 |
| Run 5 actions in the simulator | laptop | 45 ms (8.9 ms each) | measured; 1.4 ms of each is rendering the two cameras |

The model is by far the largest known part. Re-measure the laptop side with `python scripts/profile_pipeline.py`.

**Does the robot wait?**
- Wait between chunks = build request + network + model, so about 126 ms + network. The controller's time isn't added: it runs *during* the 5 actions.
- Simulation: time is paused, so the wait only makes a run take longer. It can't change the result.
- Real robot, as the code is now: 250 ms moving, then about 126 ms + network standing still, so it would pause for about a third of the time.

## 2. Inside the model

π0.5 has three parts, and only the last one repeats:

    images -> vision encoder (SigLIP) -> language model (Gemma 2B), once -> action expert (Gemma 300M), x10 denoising steps -> 10 actions

| Published timing | Vision | Language model | Action expert, 10 steps | Total |
|---|---|---|---|---|
| π0, RTX 4090, 3 images [1] | 14 ms | 32 ms | 27 ms (37%) | 73 ms |
| π0, optimized code, RTX 4090, 2 images [2] | 4.1 ms | 12.5 ms | 11.0 ms (40%) | 27.3 ms |
| π0.5, A800 [3] | 60 ms, both together | | 214 ms (78%) | 274 ms |

The action expert's share ranges from 37% to 78% depending on GPU and code, so **we must measure our own split before optimizing**.

Read from openpi's code for `pi05_libero`:
- **A third of the vision work is wasted.** The model has 3 image slots. We use 2, but the empty one is still encoded (256 tokens) and then masked out.
- **Most text tokens are padding.** The prompt is padded to 200 tokens; ours needs only about 10-15.
- Together, about 440 of 968 input tokens (45%) carry nothing.
- **The robot state isn't used.** The config sets `discrete_state_input=False`, and π0.5 has no other state input. The server requires the state, but the model acts on images and prompt only.

## 3. Improvements, in the order I'd do them

### A. No retraining
1. **Measure first.** Time vision, language model and action expert separately on the A30, using `jax.block_until_ready`. openpi's own `infer_ms` stops before the GPU has finished.
2. **Fewer denoising steps** (`num_steps`, default 10). Biggest likely gain, and only a server setting.
   - Published: official π0.5 checkpoint, LIBERO average 97.7% with 10 steps, 98.3% with **1** [4]. Another study: 97.75% to 96.75%, with 274 to 81 ms on an A800 [3].
   - Estimate for us: 124 ms falls to somewhere between 35 and 85 ms, depending on the split.
   - Test 10, 5, 2 and 1 on our cube task, which is new to the model, so the published result may not carry over.
3. **Shorten the text padding** from 200 to 32 tokens (`max_token_len`). Padding is masked, so the actions should stay the same; check by comparing outputs with fixed noise.
4. **Skip the empty image slot.** Also masked, so it should not need retraining, but it needs a small change to the model code in our own openpi copy. Same check as 3.
5. **Ask early instead of waiting** (real robot only). Request the next chunk while the current one is running. Real-time chunking [5] does this and keeps the joins smooth, without retraining. It hides the delay rather than reducing it.
6. **Faster GPU code.** realtime-vla [2] cut π0 with 2 images from 53.7 to 27.3 ms on a 4090. Large effort; π0.5 support not confirmed.

### B. Needs training
7. **Distil to 1 step** (SnapFlow [3]): 98.75% on LIBERO at 83 ms, about 12 h of training on one A800. Only worth it if plain 1-step (item 2) loses accuracy on our task.
8. **Fine-tune on our cube and bin.** Improves success, not speed. The scripted policy can generate the demonstrations.
9. **Smaller language model.** Once denoising is 1 step, the vision and language parts dominate (about 74% of the time in [3]). Shrinking them is the next step, but it is a research project.

### C. Pipeline
10. **Render cameras only when a request is due.** We render on all 5 steps but send only the last: saves about 6 ms per cycle, simulation only.
11. **Compress the images** only if the measured network time is high. JPEG would shrink 301 kB a lot but alters the pixels slightly.

### Not worth doing
- **Visual token pruning.** On π0.5, keeping 50% of the tokens gave only 1.02x, and 25% cut success from 96.6% to 91.8% for 1.03x [6].

## 4. How we'll judge a change
- Latency: 100 requests after warm-up; median and p95 round trip from this laptop.
- Success: the same 20 seeds before and after. 20 trials only reveal large drops (18/20 and 20/20 are not clearly different); use 100 for a close call.

## 5. Other to-dos
- Compare `--replan-steps` 1, 3, 5 and 10 with the real model.
- Add blue and green cubes to test whether the prompt matters.

## Results log
| Date | Change | Median / p95 ms | Success | Notes |
|---|---|---|---|---|
| | `pi05_libero` baseline | not measured yet | not measured yet | needs `iras-hub` |

## Sources
1. π0 paper, appendix table I (read via a summary of the page): https://arxiv.org/abs/2410.24164
2. Running VLAs at Real-time Speed: https://arxiv.org/abs/2510.26742
3. SnapFlow, tables 2 and 8: https://arxiv.org/abs/2604.05656
4. Let It Be Simple, table 3 (doesn't say if it is exactly openpi's `pi05_libero`): https://arxiv.org/abs/2606.05737
5. Real-time chunking: https://arxiv.org/abs/2506.07339
6. ActPrune, table II: https://arxiv.org/abs/2611.08827
