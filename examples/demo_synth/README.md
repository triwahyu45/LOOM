# Try LOOM in one minute

Run these commands from the directory containing `scripts/loom/`, `examples/` and `tests/` with `PYTHONPATH=scripts` (on PowerShell: `$env:PYTHONPATH = "scripts"`). Use Python 3 with LOOM's dependencies installed and `ffmpeg` (with libx264) and `ffprobe` on PATH. No downloads or sample footage needed. Use fresh output folders: the generator replaces files with matching names.

```sh
python examples/demo_synth/generate.py --out demo --wrap-mp4
python -m loom decompile demo/demo.mp4 -o demo-pack --mode graph+exact --budget-mib 32
python -m loom reconstruct demo-pack --mode exact --out demo.loomplanes
python -m loom verify demo-pack --reference demo/demo.mp4 --reconstructed demo.loomplanes --all
python -m loom inspect demo-pack --reference demo/demo.mp4 --port 0
```

Open the printed local URL. Step through the gold ring crossing the pink post. Compare **Layers** (editable approximation) with **Exact** (decoded picture samples, not the original MP4 bytes or audio). Stop the server with Ctrl+C.

**Your video:** replace both occurrences of the reference path in the verification and inspection steps and use your file as the decompile input. Start small with an 8-bit `yuv420p` video, a fresh pack name, and `--frames 0:12` on decompile for a 12-frame slice. Use `--mode graph` to skip residual storage; then skip exact reconstruction and verification.

## What to expect

- Without `--wrap-mp4`, Python's standard library alone creates 36 binary PPMs (320×180) and `truth.json`. `--seed` changes the background marks. Repeating the same seed gives identical PPMs and metadata, not necessarily identical encodes across FFmpeg versions.
- Add `--vfr` to also write `demo_vfr.mp4`. Compare `pts` or `vfrPts` in 1/24-second units after rescaling the MP4 time base. Both encodes are silent H.264 with B-frames.
- Zero-based: frame 0 shows teal through the ring; a white flash occupies frame 12; frames 16–18 are identical before encoding; frame 24 cuts to a light background with reversed motion. Geometry is in screen pixels, x right and y down. The flash supersedes all geometry.
- Run `python -m unittest discover -s tests -v` for the complete suite or add `-k Fixture` for generator checks only.
