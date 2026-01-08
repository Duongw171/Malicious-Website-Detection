import json
import os
import pickle
import numpy as np
from Scraper import scraper
from Config_Loader import load_config
import re
import tiktoken
from openai import OpenAI

config = load_config()
client = OpenAI(api_key=config["API_KEY"])

def get_embedding(text):
    try:
        response = client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Lỗi embed: {e}")
        return None

def clean_text(text, config):
    MAX_TOKEN = config["max_token"]
    tokenizer = tiktoken.get_encoding(config.get("tokenizer_encoding", "cl100k_base"))

    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\s*\n\s*', ' ', text)
    text = re.sub(r'[^\w\s.,:;!?@-]', '', text, flags=re.UNICODE)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()

    tokens = tokenizer.encode(text)
    if len(tokens) > MAX_TOKEN:
        first = tokens[:3000]
        mid = tokens[len(first) // 2 - 1000: len(first) // 2 + 1000]
        tail = tokens[-3000:]
        tokens = first + mid + tail
        text = tokenizer.decode(tokens)

    return text

#Nếu đã có file emb thì load ra, chưa có mới gọi API
def check_exist_emb(file_path, content):
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            return pickle.load(f)
    else:
        embedding = get_embedding(content)
        with open(file_path, "wb") as f:
            pickle.dump(embedding, f)
        return embedding

def prepare_embed_batch(domain_list):
    config = load_config()
    scrape_results = scraper(domain_list, config)

    print("Đã xong scrape")

    final_results = {}

    for domain, result_from_scraper in scrape_results.items():
        flag = result_from_scraper.get("status")
        raw_json = result_from_scraper.get("data")

        print(f"Emb cho {domain}")

        if not isinstance(raw_json, dict):
            print(f"Lỗi: Dữ liệu từ scraper cho domain {domain} không hợp lệ. Dữ liệu: {raw_json}")
            final_results[domain] = (False, {"error": "Invalid data structure from scraper", "original_data": raw_json})
            continue

        if flag in ("Err", "Ambiguous", "Exception"):
            print(f"Bỏ qua {domain} vì flag = {flag}. Errors: {raw_json.get('errors')}")
            final_results[domain] = (False, raw_json)
            continue

        domain_val = raw_json.get("domain", "")
        headers = raw_json.get("headers", {})
        raw_text = raw_json.get("text", "")

        if isinstance(headers, dict):
            headers_text = "\n".join([f"{k}: {v}" for k, v in headers.items()])
        else:
            headers_text = str(headers)

        if isinstance(raw_text, list):
            raw_text = " ".join(raw_text)

        text = clean_text(raw_text, config)
        domain_headers = f"{domain}\n{headers_text}".strip()
        domain_content = f"{domain}\n{text}".strip()

        if (not text.strip() and not domain_content.strip()) and ("error" in headers_text.lower()):
            print(f"Bỏ qua {domain_val} vì Lỗi cả 3")
            final_results[domain] = (False, raw_json)
            continue

        output_base_path = config["output_base_path"]
        emb_path = os.path.join(output_base_path, domain)
        os.makedirs(emb_path, exist_ok=True)

        try:
            # Load hoặc tạo mới emb cho domain, headers, content
            domain_emb = check_exist_emb(os.path.join(emb_path, "domain.pkl"), domain)
            headers_emb = check_exist_emb(os.path.join(emb_path, "headers.pkl"), domain_headers)
            content_emb = check_exist_emb(os.path.join(emb_path, "content.pkl"), domain_content)

            domain_emb_np = np.array(domain_emb, dtype=np.float32)
            headers_emb_np = np.array(headers_emb, dtype=np.float32)
            content_emb_np = np.array(content_emb, dtype=np.float32)

            final_results[domain] = (True, {
                "raw_json": raw_json,
                "domain_emb": domain_emb_np,
                "headers_emb": headers_emb_np,
                "content_emb": content_emb_np
            })

        except Exception as e:
            print(f"Lỗi khi xử lý embedding {domain_val}: {e}")
            final_results[domain] = (False, raw_json)

    return final_results

if __name__ == "__main__":
    domains_to_process = [
        "google.com",
        "vnexpress.net",
        "youtube.com",
        "facebook.com",
        "wikipedia.org",
        "github.com",
        "microsoft.com",
        "apple.com",
        "amazon.com",
        "fpt.com.vn",
        "vtv.vn",
        "thanhnien.vn",
        "tuoitre.vn",
        "nonexistentdomain123xyzabc.org",
        "example.com",
        "ietf.org"
    ]
    data = prepare_embed_batch(domains_to_process)

    for domain, (success, result) in data.items():
        print(f"\n--- {domain} ---")
        if success:
            print("✅ Thành công:")
            print("  - Có raw_json:", "raw_json" in result)
            print("  - Kích thước domain_emb:", result["domain_emb"].shape)
            print("  - Kích thước headers_emb:", result["headers_emb"].shape)
            print("  - Kích thước content_emb:", result["content_emb"].shape)
        else:
            print("❌ Thất bại:")
            print("  - Flag hoặc lỗi từ scraper")
            print("  - raw_json:", result)