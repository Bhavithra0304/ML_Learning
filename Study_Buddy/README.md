# Study Buddy

A simple Jupyter notebook project with **Text-to-Text (Q&A)** and **Text-to-Image** converters in one place.

## Features
- **Text-to-Text (Q&A)**: Ask questions and get answers from a local LLM using `ollama`.
- **Text-to-Image**: Generate images from text prompts using Hugging Face `diffusers` (`stabilityai/sd-turbo`), display them with `matplotlib`, and save each image inside a prompt-named subfolder under `generated_images/`.
- **Unified UI**: Interactive `ipywidgets` interface to switch between both modes in one notebook.

## Setup

1. Install the required packages:
   ```powershell
   pip install -r requirements.txt
   ```

## Project Files
- `study_buddy_converter.ipynb` — Main notebook with Text-to-Text, Text-to-Image, and the unified widget UI.
- `requirements.txt` — Python dependencies.
- `generated_images/` — Output directory where generated images are saved in subfolders named after each prompt.

