import os
import re
import math
import json
import time
import subprocess
from datetime import datetime, timedelta
import urllib.request
import feedparser
import trafilatura
from pathlib import Path
from dotenv import load_dotenv
from llama_cpp import Llama

# ----------------- CONFIGURATION -----------------
CURRENT_PATH = Path(__file__).resolve().parent
load_dotenv(CURRENT_PATH / ".env")

MODEL_PATH = CURRENT_PATH / "models/qwen2.5-3b-instruct-q4_k_m.gguf"
OUTPUT_JSON_PATH = CURRENT_PATH / "web/latest.json"

LATITUDE = os.getenv("WEATHER_LAT", "40.71")
LONGITUDE = os.getenv("WEATHER_LON", "-74.00")

DEFAULT_RSS_FEEDS = [
    {"source": "NPR - National", "url": "https://feeds.npr.org/1001/rss.xml"},
    {"source": "BBC News - World", "url": "http://feeds.bbci.co.uk/news/world/rss.xml"},
    {"source": "New York Times - World", "url": "https://rss.nytimes.com/services/xml/rss/nyt/World.xml"},
]

def load_rss_feeds():
    """Loads RSS feeds from the RSS_FEEDS env var (JSON list), falling back to defaults."""
    raw_feeds = os.getenv("RSS_FEEDS")
    if not raw_feeds:
        return DEFAULT_RSS_FEEDS
    try:
        parsed = json.loads(raw_feeds)
        if isinstance(parsed, list) and all(
            isinstance(f, dict) and "source" in f and "url" in f for f in parsed
        ):
            return parsed
        print("Warning: RSS_FEEDS in .env has an invalid schema. Using default feeds.")
    except json.JSONDecodeError as e:
        print(f"Warning: Could not parse RSS_FEEDS from .env ({e}). Using default feeds.")
    return DEFAULT_RSS_FEEDS

RSS_FEEDS = load_rss_feeds()

MAX_INITIAL_FETCH = 100
NUM_BATCHES = 5
FINAL_STORY_COUNT = 5

STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "be",
    "been", "being", "in", "on", "at", "to", "for", "with", "by", "of", "it",
    "this", "that", "these", "those", "as", "from", "has", "have", "had", "will",
    "would", "could", "should", "its", "their", "they", "he", "she", "we"
}

def has_nvidia_gpu():
    try:
        subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return -1
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0

# -------------------------------------------------

def compress_text(text: str) -> str:
    words = text.split()
    compressed = [w for w in words if w.lower() not in STOP_WORDS]
    return " ".join(compressed)

def run_llm_query(llm, system_prompt: str, user_prompt: str, max_tokens: int = 500, temp: float = 0.30) -> str:
    prompt = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    output = llm(
        prompt,
        max_tokens=max_tokens,
        stop=["<|im_end|>", "<|endoftext|>"],
        temperature=temp,
        repeat_penalty=1.05,
        echo=False
    )
    return output["choices"][0]["text"].strip()

def extract_ids_from_text(text: str, expected_count: int) -> list:
    numbers = [int(num) for num in re.findall(r'\d+', text)]
    return numbers[:expected_count]

def fetch_rss_candidates():
    print(f"[1/6] Fetching and compressing recent RSS items...")
    feed_buckets = []
    cutoff = datetime.now() - timedelta(hours=36)

    # Bare minimum fluff & topic filtering
    banned_terms = ["newsletter", "podcast", "episode", "opinion:", "editorial:", "what to know"]
    sports_terms = {"nfl", "nba", "mlb", "nhl", "soccer", "football", "basketball", "tennis", "golf", "olympic"}
    crime_terms = {
        "murder", "murderer", "execution", "executions", "shooter", "stabbing",
        "homicide", "suspect", "arrest", "arrested", "inmate", "inmates",
        "surrogacy", "nanny", "lethal", "injection", "injections", "prison"
    }

    for feed in RSS_FEEDS:
        parsed = feedparser.parse(
            feed["url"],
            agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
        feed_items = []

        for entry in parsed.entries:
            pub_time = getattr(entry, "published_parsed", None)
            if pub_time and datetime.fromtimestamp(time.mktime(pub_time)) < cutoff:
                continue

            # Strip media prefixes from title
            clean_title = re.sub(r'\b(In Pictures|Watch|Live|Exclusive|Update)\b:?\s*', '', entry.title, flags=re.IGNORECASE).strip()
            title_lower = clean_title.lower()
            url_lower = entry.link.lower()

            if any(term in title_lower or term in url_lower for term in banned_terms):
                continue

            title_tokens = set(re.findall(r'\b[a-z]+\b', title_lower))
            if title_tokens & sports_terms or title_tokens & crime_terms:
                continue

            # Strip media prefixes from summary text
            raw_summary = entry.get("summary", "")
            clean_summary = re.sub(r'<[^>]+>', '', raw_summary).strip()
            clean_summary = re.sub(r'\b(In Pictures|Watch|Live|Exclusive|Update)\b:?\s*', '', clean_summary, flags=re.IGNORECASE).strip()

            shaved_summary = compress_text(clean_summary)

            feed_items.append({
                "title": clean_title,
                "summary": shaved_summary[:200],
                "url": entry.link,
                "source": feed["source"]
            })

        feed_buckets.append(feed_items)

    # Interleave to ensure balanced batches
    interleaved = []
    max_len = max(len(b) for b in feed_buckets) if feed_buckets else 0
    for i in range(max_len):
        for b in feed_buckets:
            if i < len(b):
                interleaved.append(b[i])

    # Simple 50% overlap deduplication
    candidates = []
    current_id = 1
    for item in interleaved:
        content_words_new = {w for w in re.findall(r'\b[a-z]{4,}\b', item['title'].lower()) if w not in STOP_WORDS}

        is_duplicate = False
        for c in candidates:
            content_words_old = {w for w in re.findall(r'\b[a-z]{4,}\b', c['title'].lower()) if w not in STOP_WORDS}
            shared = content_words_new & content_words_old
            if content_words_new and len(shared) / len(content_words_new) >= 0.50:
                is_duplicate = True
                break

        if not is_duplicate:
            item["id"] = current_id
            candidates.append(item)
            current_id += 1

        if len(candidates) >= MAX_INITIAL_FETCH:
            break

    print(f"      Gathered {len(candidates)} stories for the tournament.")
    return candidates

def map_phase(llm, candidates):
    print("[2/6] Running Map Phase (Qualifiers)...")

    map_prompt = (
        "You are the front-page editor for a major American newspaper.\n"
        "Review these stories and select the 3 most significant BREAKING HARD-NEWS events.\n"
        "Prioritize major global conflicts (e.g., Ukraine, Middle East), national politics, and urgent economic developments. Reject local crime, executions, and soft features.\n\n"
        "Output ONLY the format below:\n"
        "WINNERS: [ID, ID, ID]"
    )

    map_winners = []
    batches = NUM_BATCHES if len(candidates) >= NUM_BATCHES else 1
    batch_size = math.ceil(len(candidates) / batches)

    for i in range(0, len(candidates), batch_size):
        batch = candidates[i:i + batch_size]
        batch_text = "\n".join([f"[ID: {item['id']}] {item['title']} - {item['summary']}" for item in batch])

        print(f"      Judging batch {i//batch_size + 1}/{batches} ({len(batch)} stories)...")

        response = run_llm_query(llm, map_prompt, batch_text, max_tokens=75, temp=0.10)
        winning_ids = extract_ids_from_text(response, expected_count=3)

        for item in batch:
            if item["id"] in winning_ids:
                map_winners.append(item)

    print(f"      {len(map_winners)} stories advanced to the finals.")
    return map_winners

def reduce_phase(llm, semi_finalists):
    print("[3/6] Running Reduce Phase (The Finals)...")

    reduce_prompt = (
        f"You are the Executive Editor of a major American newspaper. Review these {len(semi_finalists)} finalists.\n"
        "Select the 8 most important stories for today's front page.\n"
        "Rank them from MOST important (Lead Story) to LEAST important.\n"
        "The Lead Story MUST be a major global conflict (e.g., Ukraine, Middle East) or a historic national event. Do NOT place court cases or lawsuits in the top spots.\n\n"
        "Output ONLY the format below:\n"
        "WINNERS: [1st_ID, 2nd_ID, 3rd_ID, 4th_ID, 5th_ID, 6th_ID, 7th_ID, 8th_ID]"
    )

    list_text = "\n".join([f"[ID: {item['id']}] {item['title']}" for item in semi_finalists])
    response = run_llm_query(llm, reduce_prompt, list_text, max_tokens=60, temp=0.10)
    final_ids = extract_ids_from_text(response, expected_count=8)

    # Reconstruct the queue based entirely on the LLM's ranked choices
    final_winners = []
    for f_id in final_ids:
        for item in semi_finalists:
            if item["id"] == f_id and item not in final_winners:
                final_winners.append(item)
                break

    # Emergency backfill if the LLM outputted fewer than 8
    for item in semi_finalists:
        if len(final_winners) >= 10:
            break
        if item not in final_winners:
            final_winners.append(item)

    return final_winners

def draft_articles(llm, final_winners):
    print("[4/6] Drafting final articles...")

    writer_system_prompt = (
        "You are a hard-news reporter for a prestigious American broadsheet.\n"
        "Based on the provided text, write a formal, strictly objective news report.\n\n"
        "Format your reply exactly like this:\n"
        "HEADLINE: A formal print headline under 10 words (No quotes or brackets).\n"
        "CATEGORY: A 1-to-2 word topic label.\n"
        "ARTICLE:\n"
        "Write 3 to 4 paragraphs using the inverted pyramid structure.\n"
        "Do NOT repeat the headline in the text. Do NOT use datelines. Do NOT use first-person pronouns."
    )

    finished_stories = []
    importance_scale = [10, 8, 6, 4, 3]

    for item in final_winners:
        if len(finished_stories) >= FINAL_STORY_COUNT:
            break

        print(f"      Scraping & Drafting ({len(finished_stories)+1}/{FINAL_STORY_COUNT}): {item['title'][:50]}...")

        # Use Googlebot headers to bypass WAF (like Datadome/Cloudflare) blocking the default fetcher
        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "X-Forwarded-For": "66.249.66.1"
        }

        html_content = None
        try:
            req = urllib.request.Request(item['url'], headers=headers)
            with urllib.request.urlopen(req, timeout=10) as response:
                html_content = response.read().decode('utf-8', errors='ignore')
        except Exception:
            pass

        full_text = trafilatura.extract(html_content) if html_content else None

        if not full_text or len(full_text.strip()) < 100:
            print("      --> Full scrape failed. Falling back to RSS summary.")
            full_text = item.get('summary', '')
            if not full_text:
                continue

        raw_output = run_llm_query(llm, writer_system_prompt, f"STORY TITLE: {item['title']}\n\nSOURCE TEXT:\n{full_text[:2500]}", max_tokens=800, temp=0.35)

        # Extract the new headline, stripping quotes and brackets
        headline = item["title"]
        head_match = re.search(r"HEADLINE:\s*([^\n\r]+)", raw_output, re.IGNORECASE)
        if head_match:
            cand_head = re.sub(r'^[\["\'\s]+|[\]"\'\s]+$', '', head_match.group(1).strip())
            if len(cand_head) > 5:
                headline = cand_head

        category = "General"
        cat_match = re.search(r"CATEGORY:\s*([^\n\r]+)", raw_output, re.IGNORECASE)
        if cat_match:
            category = cat_match.group(1).strip()

        article_body = raw_output.split("ARTICLE:", 1)[1].strip() if "ARTICLE:" in raw_output else raw_output

        # Clean paragraphs
        paragraphs = [p.strip() for p in re.split(r'\n+', article_body) if p.strip()]
        cleaned_paragraphs = []

        # Create a normalized version of the LLM headline for comparison (alphanumeric only)
        norm_headline = re.sub(r'[^a-z0-9]', '', headline.lower())

        for p in paragraphs:
            # Drop meta-labels
            if re.match(r'^(headline|title|category|paragraph \d+):', p, re.IGNORECASE):
                continue

            # Drop the paragraph if it is just regurgitating the new headline we just extracted
            norm_p = re.sub(r'[^a-z0-9]', '', p.lower())
            if norm_headline and len(norm_headline) > 10 and norm_p.startswith(norm_headline[:20]):
                continue

            # Drop classic wire datelines (e.g. "Washington (AP) —")
            p = re.sub(r'^([A-Z\s,]{3,30}?)(?:\(AP\)|\(Reuters\))?\s*[—–-]\s*', '', p)

            if len(p) > 20:
                cleaned_paragraphs.append(p)

        if not cleaned_paragraphs:
            continue

        finished_stories.append({
            "title": headline,
            "category": category,
            "importance": importance_scale[len(finished_stories)],
            "source": item["source"],
            "url": item["url"],
            "paragraphs": cleaned_paragraphs
        })

    return finished_stories

def fetch_weather():
    print("[5/6] Fetching local weather...")
    url = f"https://api.open-meteo.com/v1/forecast?latitude={LATITUDE}&longitude={LONGITUDE}&current=temperature_2m,weather_code&timezone=auto"

    weather_desc = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Fog", 48: "Depositing rime fog",
        51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
        61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
        95: "Thunderstorm"
    }

    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'DailyNewspaper/1.0'})
        with urllib.request.urlopen(req, timeout=5) as response:
            data = json.loads(response.read().decode())
            current = data.get("current", {})
            temp = current.get("temperature_2m", "N/A")
            code = current.get("weather_code", 0)
            condition = weather_desc.get(code, "Variable")
            print(f"      -> {temp}°C, {condition}")
            return {"temperature_celsius": temp, "condition": condition}
    except Exception as e:
        print(f"      -> Weather fetch failed: {e}")
        return {"temperature_celsius": "N/A", "condition": "Unavailable"}

def export_json(stories, weather_data):
    print("[6/6] Exporting edition...")
    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "edition_date": datetime.now().strftime("%A, %B %d, %Y"),
        "generated_at": datetime.now().strftime("%I:%M %p"),
        "weather": weather_data,
        "story_count": len(stories),
        "stories": stories
    }

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Done! Saved to {OUTPUT_JSON_PATH}")

def main():
    start = time.time()
    candidates = fetch_rss_candidates()
    if not candidates:
        return

    llm = Llama(
        model_path=str(MODEL_PATH),
        n_gpu_layers=has_nvidia_gpu(),
        n_ctx=2048,
        n_threads=2,
        n_batch=256,
        use_mmap=False,
        verbose=False
    )

    semi_finalists = map_phase(llm, candidates)
    finalists = reduce_phase(llm, semi_finalists)
    stories = draft_articles(llm, finalists)

    del llm

    weather = fetch_weather()
    export_json(stories, weather)
    print(f"Total execution time: {round((time.time() - start) / 60, 2)} minutes.")

if __name__ == "__main__":
    main()