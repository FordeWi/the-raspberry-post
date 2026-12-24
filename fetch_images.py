import os
import io
import json
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from PIL import Image, ImageEnhance, ImageFilter

# Paths
CURRENT_PATH = Path(__file__).resolve().parent
JSON_PATH = CURRENT_PATH / "web/latest.json"
IMAGE_DIR = CURRENT_PATH / "web/images"

def setup_image_directory():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
    else:
        for file in os.listdir(IMAGE_DIR):
            if file.endswith((".jpg", ".png", ".webp")):
                os.remove(os.path.join(IMAGE_DIR, file))

def get_og_image_url(url):
    """Attempts to find the og:image URL, falling back to a headless browser API if blocked by the WAF."""
    # 1. Try a standard request masquerading as the Facebook crawler
    headers = {
        "User-Agent": "facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, 'html.parser')
            og = soup.find("meta", property="og:image")
            if og and og.get("content"):
                return og["content"]
    except Exception:
        pass

    # 2. Fallback: If 403 Forbidden, use Microlink's free public API to bypass Datadome/Cloudflare
    try:
        api_url = f"https://api.microlink.io/?url={url}"
        resp = requests.get(api_url, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            img_url = data.get("data", {}).get("image", {}).get("url")
            if img_url:
                return img_url
    except Exception:
        pass

    return None

def fetch_article_image(url, story_index):
    try:
        # Get the image URL
        img_url = get_og_image_url(url)

        if not img_url:
            print(f"      -> No image found or WAF blocked meta-scraping for {url}")
            return None

        # Fetch the actual image using a standard browser agent
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        }
        img_response = requests.get(img_url, headers=headers, timeout=15)
        img_response.raise_for_status()

        # Force the output to PNG to protect the dither pattern
        filename = f"story_{story_index}.png"
        filepath = os.path.join(IMAGE_DIR, filename)

        # Process the image directly from memory
        with Image.open(io.BytesIO(img_response.content)) as img:
            gray = img.convert('L')

            # 1. Standardize the canvas size to 1200px
            w, h = gray.size
            base_width = 1200
            ratio = base_width / float(w)
            base_h = int(float(h) * ratio)
            gray = gray.resize((base_width, base_h), Image.Resampling.LANCZOS)

            # 2. Pre-Processing for Clarity & Punch
            # Sharpen the image heavily so structural lines survive the dither
            gray = gray.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))

            # Boost the contrast by 25% to force distinct highlights and shadows
            contrast_enhancer = ImageEnhance.Contrast(gray)
            gray = contrast_enhancer.enhance(1.35)

            # Brighten it slightly to compensate for the overall darkening of black ink dots
            brightener = ImageEnhance.Brightness(gray)
            gray = brightener.enhance(1.15)

            # 3. 1000px Dot Size
            dither_width = 1000
            dither_ratio = dither_width / float(base_width)
            dither_h = int(float(base_h) * dither_ratio)
            shrunk = gray.resize((dither_width, dither_h), Image.Resampling.LANCZOS)

            # 4. Apply pure 1-bit Dither
            dithered = shrunk.convert('1')

            # 5. Scale back to 1200px using NEAREST to lock the dots in sharply
            final_img = dithered.resize((base_width, base_h), Image.Resampling.NEAREST)

            # 6. Save strictly as PNG
            final_img.save(filepath, format="PNG")

        return f"images/{filename}"

    except Exception as e:
        print(f"      -> Failed to fetch or dither image for {url}: {e}")
        return None

def main():
    print("Starting Photo Desk...")
    setup_image_directory()

    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    for idx, story in enumerate(data.get("stories", [])):
        print(f"Fetching photo for: {story['title'][:40]}...")
        local_image_path = fetch_article_image(story["url"], idx)
        story["local_image"] = local_image_path if local_image_path else None

    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print("Photo Desk complete.")

if __name__ == "__main__":
    main()
