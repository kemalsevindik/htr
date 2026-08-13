# HTR — El Yazısından Metne (CRNN + CTC)

İngilizce el yazısı satır görüntülerini metne çeviren bir CRNN (CNN + BiLSTM + CTC) modeli. IAM Handwriting Database üzerinde eğitilmek üzere hazırlandı.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Veri seti (IAM Handwriting Database)

Resmi site (fki.tic.heia-fr.ch) kayıt gerektiriyor ve şu an erişilemiyor. Bunun yerine Kaggle'daki tam mirror kullanılıyor:

https://www.kaggle.com/datasets/ngkinwang/iam-dataset

(`nibinv23/iam-handwriting-word-database` de aynı veriyi içeriyor ama oradaki `words.txt` kaynağında 2MB'de kesik/bozuk — kullanma.)

1. Kaggle hesabınla "Download" ile zip'i indir (~1.17GB).
2. İçeriği `data/raw/` altına çıkart:

```
data/
  raw/
    linux_gt.txt
    train_gt.txt
    val_gt.txt
    words/a01/a01-000u/a01-000u-00-00.png ...
```

Not: Kod hem bu basit `<yol>\t<transkripsiyon>` formatını hem de IAM'in orijinal `words.txt`/`lines.txt` formatını otomatik algılar (dosyanın ilk satırında tab karakteri var mı diye bakar).

## Eğitim

```bash
python src/train.py --annotation data/raw/train_gt.txt --images-root data/raw
```

Doğrulama için `data/raw/val_gt.txt`'i ayrı bir `--val-annotation` olarak değil, `--val-ratio` ile `train_gt.txt`'ten otomatik ayırıyoruz (basitlik için tek dosya yeterli, iki dosyayı ayrı ayrı yönetmeye gerek yok).

Önemli argümanlar: `--epochs`, `--batch-size`, `--lr`, `--val-ratio`, `--checkpoint-dir`.

En iyi model `checkpoints/best.pt`, son epoch `checkpoints/last.pt` olarak kaydedilir. İlerleme her epoch sonunda karakter hata oranı (CER) olarak yazdırılır.

## Tahmin (inference)

```bash
python src/infer.py --checkpoint checkpoints/best.pt --image path/to/line.png
```

## Mimari

- Görüntü yüksekliği 32px'e sabitlenir, genişlik 800px'e kadar pad edilir.
- CNN: 7 konvolüsyon katmanı + maxpool ile özellik haritası (1 x W/4).
- 2 katmanlı BiLSTM (256 hidden) ile sıralı özellik çıkarımı.
- CTC loss ile hizasız (image, text) çiftlerinden doğrudan eğitim.
- Greedy CTC decode ile çıkarım.
