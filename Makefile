.PHONY: help data embed train trends live api app test collector-status collector-stop
help:
	@echo "data | embed (RunPod GPU) | train | trends | live | api | app | test | collector-status | collector-stop"
data:
	uv run python get_data.py
embed:
	cd ../runpod && uv run python launch.py start --job hnintel.gpu_embed --image pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime --data hn.tar --pip "sentence-transformers pandas pyarrow" --budget 1500 --disk 30
train:
	uv run python -m hnintel.train
trends:
	uv run python -m hnintel.trends --asof 2026-11-19
live:
	uv run python -m hnintel.live --age 60 && uv run python -m hnintel.live --age 30
api:
	uv run uvicorn hnintel.api.fast:app --port 8000
app:
	uv run streamlit run app.py
test:
	uv run pytest -q
collector-status:
	systemctl --user list-timers hn-collector.timer --no-pager; journalctl --user -u hn-collector.service -n 5 --no-pager -o cat
collector-stop:
	systemctl --user disable --now hn-collector.timer
