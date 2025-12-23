# myAPI

Bu servis, `synthesize.py` komutunu çalıştırır ve oluşan sonuç klasöründen `.wav` + `.png` dosyalarını tek bir ZIP olarak döndürür.

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`.env.example` dosyasını `.env` olarak kopyalayıp `SYNTH_WORKDIR` yolunu ayarlayın.

## Çalıştırma

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Web UI (HTML/CSS/JS)

```powershell
cd web
python -m http.server 5500
```

Sonra tarayıcıdan `http://127.0.0.1:5500` açıp API base'i `http://127.0.0.1:4004` bırak.

## Kullanım

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/synthesize -ContentType 'application/json' -Body '{"text":"merhaba"}' -OutFile result.zip
```

ZIP içinden `*.wav` ve `*.png` çıkar.
