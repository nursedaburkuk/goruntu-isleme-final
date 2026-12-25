# Sayısal Görüntü İşleme Final Projesi: Çekirdek Düzeyinde Sekans Tanıma

**Öğrenci:** Nurseda Akgül · **Numara:** 244329048 · **SON_BES:** 29048 · **SEED:** 31074

Fluo-N2DH-GOWT1 veri setinin 01 (sınıf 0) ve 02 (sınıf 1) sekansları, segmentasyonla elde edilen
çekirdeklerden çıkarılan 24 öznitelikle çekirdek ve kare düzeyinde ayırt edilmektedir.
Yöntem A vizedeki klasik işlem hattıdır (E45), Yöntem B sıfırdan eğitilen U-Net'tir.

## Veri

Resmî eğitim arşivi: <https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip>

Arşiv `data/` klasörüne açılır (`data/Fluo-N2DH-GOWT1/01`, `01_GT`, `01_ST`, `02`, ...).
Ham görüntüler, maskeler ve görüntü içeren notebook çıktıları depoya eklenmemiştir.

Zaman blokları (iki sekansta aynı): test 000–016, tampon 017–021, doğrulama 022–037, tampon 038–042,
geliştirme 043–091.

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Çalıştırma sırası

`main.ipynb` aşağıdaki adımları sırayla çalıştırır; her adım `src/` altındaki bir betiği çağırır.

| Sıra | Betik | Çıktı |
|---|---|---|
| 1 | `src/data_split.py` | `split.csv`, `inventory.csv`, `gt_coverage.csv`, `track_overlap.csv`, `vize_overlap.csv` |
| 2 | `src/method_a.py` | Yöntem A maskeleri ve etiketleri (yerel), `timing_A.csv` |
| 3 | `UNet_Starter.ipynb` (Colab) | `best_model.pth`, `training.csv`, `unet_config.json`, `unet_validation.csv`, ikili maskeler |
| 4 | `src/method_b.py` | Yöntem B maskeleri ve etiketleri (yerel), `timing_B.csv` |
| 5 | `src/separation_experiment.py` | `separation_experiment.csv` (ortak ayırma kuralı, yalnızca doğrulama) |
| 6 | `src/extract.py A|B raw|minmax|clahe` | çekirdek öznitelikleri |
| 7 | `src/glcm_experiment.py A B` | `glcm_experiment.csv` |
| 8 | `src/classify.py A|B` | seçim, D01–D16 tahminleri, doğrulama ölçütleri |
| 9 | `src/merge_outputs.py commit1` | `cells.csv`, `frames.csv`, `selection.csv`, `predictions.csv`, `training.csv` |

| 10 | `src/merge_outputs.py commit2`, `src/evaluate_test.py` | `segmentation.csv`, `metrics.csv` |
| 11 | `src/controls.py boundary|tra A B` | `boundary_matches.csv`, `boundary_summary.csv`, `tra_matches.csv` |
| 12 | `src/bonus.py` | `bonus_b2.csv`, `bonus_b3.csv`, `bonus_b4.csv` |
| 13 | `src/figures.py` | `figures/` (ham görüntü içermeyen grafikler) |
| 14 | `src/cleanup_check.py` | `cleanup_check.csv` (son işlemle kaybedilen gerçek çekirdekler) |
| 15 | `src/error_counts.py` | `error_counts.csv` (birleşme, parçalanma, fazladan saptama, kaçırma) |

Görsel tahmin kontrolü: `visual_guesses.csv` (tahminler sayısal sonuçlar görülmeden kaydedilmiştir; görüntüler depoda yoktur).

Test kaydı: ilk commit `8a4c577` yapılandırmayı ve A/B test tahminlerini (`predictions.csv`) içerir; test ölçütleri
(`metrics.csv`, `segmentation.csv`) ve kontroller ikinci commit'te eklenmiştir.

## U-Net eğitimi

`UNet_Starter.ipynb` dersin başlangıç defteridir; yalnızca `SON_BES = '29048'` girilmiş ve `PILOT = False`
yapılmıştır. Önce `PILOT = True` ile kısa deneme, ardından nihai eğitim Google Colab'da çalıştırıldı.
Colab GPU kotası dolu olduğundan iki çalışma da CPU çalışma zamanında yapıldı (`unet_config.json`:
`device = cpu`). Nihai eğitim 11. epoch'ta erken durdu; en iyi model 6. epoch (doğrulama ST Dice 0,9538).
Ağırlıklar: `best_model.pth`.

## Yeniden üretilebilirlik ve donanım

- Seed: 31074 (SON_BES 29048 + 2026), bölünme ve tüm rastgele seçimlerde.
- Yerel analiz: Linux, Intel Xeon 2,10 GHz, 2 çekirdek, GPU yok. Süre ölçümleri (ms/kare) iki yöntem için
  aynı makinede CPU ile alınmıştır.
- U-Net eğitimi: Google Colab, CPU çalışma zamanı, torch 2.14.1+cpu.
- Yöntem B maskeleri `best_model.pth` ile yerelde yeniden üretildiğinde Colab maskeleriyle piksel piksel aynıdır.
