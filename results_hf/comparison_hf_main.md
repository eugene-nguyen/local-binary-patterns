| Method | Accuracy | AUC | F1 | EER | Latency (ms/img) | Throughput (img/s) | Model file (KB) | Stored values / params | Interpretability |
|---|---|---|---|---|---|---|---|---|---|
| LBP + svm_rbf | **0.849** | **0.925** | **0.842** | **0.150** | 14.24 | 69 | 43990 | 5,622,027 | RBF kernel: no direct feature weights; only post-hoc explanations |
| LBP + logreg | 0.762 | 0.859 | 0.776 | 0.229 | 11.42 | 85 | 33 | 3,457 | weight map per face cell; top 5 of 64 cells hold 14% of the weight |
| Frequency + svm_rbf | 0.666 | 0.737 | 0.693 | 0.333 | 3.06 | 321 | 2582 | 322,659 | RBF kernel: no direct feature weights; only post-hoc explanations |
| Frequency + logreg | 0.639 | 0.679 | 0.659 | 0.355 | **2.80** | **347** | **3** | **193** | weight per frequency band; highest third of frequencies holds 24% of the weight |
| GANomaly (latent) | 0.500 | 0.384 | 0.000 | 0.588 | 12.44 | 77 | 41933 | 10,723,712 | pixel error maps show where a face is hard to reconstruct; the latent score itself has no spatial explanation |
| GANomaly (recon) | 0.500 | 0.368 | 0.000 | 0.585 | 12.44 | 77 | 41933 | 10,723,712 | pixel error maps show where a face is hard to reconstruct; the latent score itself has no spatial explanation |

Test images: 800. Latency is single-image, end to end, on one CPU (AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD (24 threads)); compare rows only within this run.
