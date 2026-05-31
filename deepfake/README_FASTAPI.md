# Deepfake Detector Web (FastAPI)

## 1) Tao moi truong ao (Windows PowerShell)

```powershell
cd d:\deepfake
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Neu bi chan script, chay tam thoi:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## 2) Cai thu vien

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Chay server

```powershell
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

## 4) Mo giao dien

Mo trinh duyet tai:

http://127.0.0.1:8000

## Luu y

- App tu dong tim model theo thu tu uu tien:
  1. deepfake_cnn_lstm_best.pt
  2. deepfake_cnn_lstm_colab_t4_final.pt
  3. outputs/checkpoints/deepfake_cnn_lstm_best.pt
  4. outputs/checkpoints/deepfake_cnn_lstm_colab_t4_final.pt
- Dinh dang video ho tro: .mp4, .avi, .mov, .mkv, .webm
- Neu server bao loi nap model, kiem tra model .pt nam trong thu muc d:\deepfake
