# The Raspberry Post


<img width="3840" height="2160" alt="the_raspberry_post" src="https://github.com/user-attachments/assets/9ca6659b-5408-4352-bae5-d9f6b906174b" />


[Live Sample Edition](https://fordewi.github.io/the-raspberry-post/)


## Overview

The Raspberry Post is a dynamically generated morning newspaper designed to be run on a Raspberry Pi 4 or higher. It scrapes provided RSS feeds, selects the most important stories of the day, and generates short descriptions of each event. It then pulls pictures for each article and applies modifications using the Pillow package to emulate the appearance of a 70s-era NYT newspaper. The entire pipeline generally completes in under 30 minutes on a Raspberry Pi 4 Model B using Qwen2.5-3B with 4-bit quantization.


## Process

The pipeline executes in four major steps: three for newspaper generation and one for images.


### 1. RSS Ingestion and Compression

The program starts by pulling a maximum of 100 shortened articles posted to the RSS feeds chosen in the `.env` file in the last 36 hours. They are filtered to remove certain topics that are generally less impactful but can bias the model due to their incendiary language.

It then performs an additional filtering step to begin sorting out repeated topics and shortening the articles by removing words that do not directly convey facts (stop-words).


### 2. Story Selection

The candidate articles are then split into 5 batches; 20 articles per batch being the maximum that can realistically fit within the Qwen model's 2048-token context window.

The LLM then runs inference with a low temperature to select only the 3 most important stories, according to the provided guidelines. This is run on each batch, with a maximum output of 15 stories.

A final inference is run, ranking the 8 most important stories to draft articles about.


### 3. Article Drafting and Weather

`trafilatura` is used to scrape the full content of each top-ranked article, falling back on the RSS summary if any block scraping attempts.

The LLM is run with a higher temperature to draft a total of 5 output articles, then a regex script strips out datelines and repeats of the title. If earlier scraping or drafting fails, the script will fall back to up to 3 backup stories, hence the 8 ranked earlier.

Finally, Open-Meteo is used to fetch the weather at the location specified in the `.env` file, and the final data is output to `web/latest.json`.


### 4. Photos and Halftone Dithering

A vital part of the classic newspaper experience is the black-and-white photos in a certain style caused by the printers of the time. The final part of the pipeline, `fetch_images.py`, emulates this style.

Image metadata is fetched from each of the articles chosen in the final stage of story selection, and a download to memory is attempted on the picture, with a Microlink API fallback to bypass WAF protection, if present.

Then, numerous modifications are made to the image using Pillow:
* The image is converted to grayscale.
* The canvas is resized to 1200px.
* The image is sharpened substantially, boosted in contrast, and brightened.
* The canvas is resized again to 1000px, a 1-bit dither is applied, and then the canvas is upscaled back to 1200px using nearest-neighbor, slightly increasing the size of the dots.

Finally, the output images are saved to `web/images`.


## Setup

Use `python -m venv .venv` to create the initial virtual environment, then `pip install -r requirements.txt` inside the venv to download required packages.

Download the Qwen2.5-3B model (`qwen2.5-3b-instruct-q4_k_m.gguf`) from HuggingFace or any other legitimate source, and place it in the `models/` folder.
* If using a different model, place that model in the `models/` folder instead, then alter the `MODEL_PATH` variable at the top of `generate_newspaper.py` to point to the correct filename.

Copy `.env.example` to `.env`, and update latitude, longitude, and optionally RSS feeds.

If running on a system that supports CUDA, it will be automatically detected and used instead. CUDA is not necessary unless using far more powerful models than intended.

Optionally, configure a cron job to run `./run_newspaper.sh` every morning automatically. Aim for an hour before your usual wake-up time.


## Usage

There are two primary ways to run the pipeline; option 1 is almost always preferred.

1. On a Linux system, run `chmod +x run_newspaper.sh` to designate `run_newspaper.sh` as executable, then `./run_newspaper.sh`. This automatically runs all required scripts and can be automated using a daily cron job.

2. Inside the venv, run `python generate_newspaper.py` then `python fetch_images.py`, in that order.

Both options output a `web/latest.json` file and five images to the `web/images` directory. `index.html` will dynamically fetch the content from `latest.json`, and it can be served locally or forwarded to the Internet using a system like cloudflared.


## Attribution

Google Gemini 3.1 Pro was used during development through a non-agentic workflow. All generated code has been manually reviewed, tested, and verified.

* **LLM:** [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF) by the Qwen Team (Alibaba Cloud), licensed under Apache 2.0, run locally via [llama.cpp](https://github.com/ggml-org/llama.cpp) / `llama-cpp-python`.
* **Weather Data:** Provided by [Open-Meteo.com](https://open-meteo.com/) (licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
* **Image Metadata Fallback:** [Microlink API](https://microlink.io/).
* **News Content:** All source articles, headlines, and photographs remain the property of their respective RSS publishers.
