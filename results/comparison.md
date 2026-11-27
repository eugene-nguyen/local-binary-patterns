### Frame-level AUC

| Train -> Test | LBP (SVM) | LBP (LogReg) | Freq (SVM) | Freq (LogReg) | GANomaly (latent) | GANomaly (recon) |
|---|---|---|---|---|---|---|
| hf_faces -> hf_faces (within) | **0.896** | 0.803 | 0.708 | 0.672 | 0.419 | 0.368 |
| kaggle_dfd -> kaggle_dfd (within) | **0.820** | 0.775 | 0.768 | 0.676 | 0.528 | 0.490 |
| hf_faces -> kaggle_dfd (cross) | 0.513 | **0.596** | 0.545 | 0.438 | 0.523 | 0.516 |
| kaggle_dfd -> hf_faces (cross) | 0.501 | **0.580** | 0.449 | 0.524 | 0.394 | 0.406 |

### Video-level AUC

| Train -> Test | LBP (SVM) | LBP (LogReg) | Freq (SVM) | Freq (LogReg) | GANomaly (latent) | GANomaly (recon) |
|---|---|---|---|---|---|---|
| hf_faces -> hf_faces (within) | **0.896** | 0.803 | 0.708 | 0.672 | 0.419 | 0.368 |
| kaggle_dfd -> kaggle_dfd (within) | **0.902** | 0.898 | 0.847 | 0.745 | 0.527 | 0.492 |
| hf_faces -> kaggle_dfd (cross) | 0.516 | **0.668** | 0.592 | 0.426 | 0.524 | 0.532 |
| kaggle_dfd -> hf_faces (cross) | 0.501 | **0.580** | 0.449 | 0.524 | 0.394 | 0.406 |

Higher is better; 0.5 is chance. Bold = best in row. GANomaly scores below 0.5 mean fakes reconstructed more consistently than real faces.