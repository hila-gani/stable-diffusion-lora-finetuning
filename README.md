# Stable Diffusion LoRA Fine-Tuning, SDEdit & Membership Inference

Personalizing a text-to-image diffusion model to a specific object, editing real photos with it, and testing what a fine-tuned model reveals about its training data.

Done as part of the Image Processing course at the Hebrew University of Jerusalem (2026), on top of the Hugging Face `diffusers` DreamBooth-LoRA example script.

**Stack:** Python, PyTorch, Hugging Face Diffusers / Accelerate / PEFT, Stable Diffusion v1.5, scikit-image, Google Colab (GPU)

## 1. DreamBooth + LoRA fine-tuning

I photographed one white leather boot (4 photos, [`data/xyzboot`](data/xyzboot)) and fine-tuned Stable Diffusion v1.5 with **DreamBooth + LoRA** to bind the rare token `xyzboot` to it. Only small low-rank adapter weights are trained; the base model stays frozen.

- 500 training steps, learning rate 1e-4, resolution 512, batch size 1
- Checkpoints and validation images every 50 steps, used to follow the model from **underfitting** (generic boots) through **convergence** (the boot, in varied scenes) to **overfitting** (outputs that copy the training photos)
- Also compared a diverse dataset with a low-variety one under the same hyperparameters: low variety leads to less varied outputs and background "leaking" into new scenes

| Beach | Moon | Wooden floor |
|---|---|---|
| ![](results/dreambooth_beach.png) | ![](results/dreambooth_moon.png) | ![](results/dreambooth_wood_floor.png) |

## 2. SDEdit: editing a real photo

SDEdit adds a controlled amount of noise to an input image and denoises it with a text prompt. `strength` sets the trade-off between keeping the original structure and following the prompt.

Three noise levels. Each image: input | base model | fine-tuned (LoRA) model.

| strength 0.2 | strength 0.5 | strength 0.8 |
|---|---|---|
| ![](results/sdedit_strength_0.2.png) | ![](results/sdedit_strength_0.5.png) | ![](results/sdedit_strength_0.8.png) |

Low strength barely changes the photo; high strength follows the prompt but loses the composition; around 0.5 keeps the structure while visibly applying the prompt.

**Method comparison:** original | SDEdit (base model) | SDEdit + DreamBooth LoRA. Combining both keeps the photo's composition *and* the boot's identity.

![](results/comparison_beach.png)
![](results/comparison_moon.png)

## 3. Membership inference

**Question:** given a LoRA checkpoint (trained on photos of one person) and 6 images, which images were in its training set?

**Approach** ([`membership_inference.py`](membership_inference.py)): a fine-tuned model reconstructs its own training images more faithfully. Each image goes through img2img at low strength (0.2) with a fixed prompt containing the LoRA's token and a fixed seed, and is compared to the original:

```
score = MSE + (1 - SSIM)        # lower = more faithful reconstruction
score < 0.5  ->  TRAIN
```

| image | score | MSE | SSIM | prediction |
|---|---|---|---|---|
| a | 0.665 | 0.016 | 0.352 | NON-TRAIN |
| b | 0.439 | 0.008 | 0.570 | **TRAIN** |
| c | 0.601 | 0.014 | 0.413 | NON-TRAIN |
| d | 0.528 | 0.010 | 0.482 | NON-TRAIN |
| e | 0.425 | 0.008 | 0.583 | **TRAIN** |
| f | 0.347 | 0.004 | 0.658 | **TRAIN** |

The challenge images and checkpoint were provided by the course and are not included here.

## Repository

```
stable_diffusion_lora.ipynb   # full pipeline (Colab): training, generation, SDEdit, membership inference
membership_inference.py       # membership inference as a standalone script
data/xyzboot/                 # training photos (downscaled)
data/sdedit_input/            # input photo for SDEdit
results/                      # generated images
```

## Running

Open `stable_diffusion_lora.ipynb` in Google Colab with a GPU runtime and run the cells in order. The setup cell downloads the `diffusers` DreamBooth-LoRA training script.

```bash
# membership inference on your own checkpoint
pip install -r requirements.txt
python membership_inference.py --images path/to/images --lora path/to/checkpoint --prompt "a photo of TOK person"
```
