import os
import json
import shutil
import threading
import undetected_chromedriver as uc
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import dns.resolver
from Config_Loader import load_config
from Content_Checker import check_content
import socket
import ipwhois
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
import requests, time, sys

driver_init_lock = threading.Lock()

# Phần scrape content
def setup_driver(config):
    options = Options()
    driver_config = config.get("driver", {})

    # Tùy chỉnh trong config.yaml
    if driver_config.get("headless", True):
        options.add_argument("--headless")

    log_level = driver_config.get("log_level", 3)
    options.add_argument(f"--log-level={log_level}")

    user_agent = driver_config.get("user_agent", "")
    if user_agent:
        options.add_argument(f"user-agent={user_agent}")

    # Cài chế độ mặc định
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--ignore-certificate-errors")
    options.add_argument("--incognito")

    import platform
    if platform.system() == "Windows":
        uc_base_dir = os.path.expandvars(r"%APPDATA%\undetected_chromedriver")
        uc_driver_exe_path = os.path.join(uc_base_dir, "undetected_chromedriver.exe")
    else:
        uc_base_dir = os.path.expanduser("~/.undetected_chromedriver")
        uc_driver_exe_path = os.path.join(uc_base_dir, "undetected_chromedriver")

    if os.path.exists(uc_driver_exe_path):
        try:
            os.remove(uc_driver_exe_path)
        except OSError as e_remove:
            print(f"Could not remove {uc_driver_exe_path} before lock: {e_remove}. It might be in use.",
                  file=sys.stderr)

    with driver_init_lock:
        try:
            # Khởi tạo driver
            driver = uc.Chrome(options=options)
            return driver
        except Exception as e:
            print(f"Lỗi driver trong setup_driver (thread {threading.get_ident()}): {e}", file=sys.stderr)
            # Xử lý dọn dẹp cache nếu vẫn lỗi
            uc_base_dir = os.path.expandvars(r"%APPDATA%\undetected_chromedriver")
            if "Cannot create a file when that file already exists" in str(e):
                print(f"WinError 183 persisted. Trying to remove entire uc cache dir: {uc_base_dir}")
                try:
                    if os.path.exists(uc_base_dir):
                        shutil.rmtree(uc_base_dir, ignore_errors=True)
                        print(f"Removed {uc_base_dir}. Retrying uc.Chrome() might work on next script run.")
                except Exception as e_rm_base:
                    print(f"Could not remove {uc_base_dir}: {e_rm_base}")
            return None

def get_content_and_headers(driver, domain, config):
    text = ""
    user_agent = config.get('user_agent', "Mozilla/5.0")
    scroll_pauses = config.get('scroll_pauses')
    scroll_delay = config.get('scroll_delay')

    # Thực hiện yêu cầu HTTP để lấy header
    try:
        response = requests.get(domain, timeout= (3, 3), headers={"User-Agent": user_agent})
        headers = dict(response.headers)
    except Exception as e:
        headers = {"error": str(e)}

    # Tiến hành xử lý với Selenium để crawl content
    try:
        driver.get(domain)
        WebDriverWait(driver, config['selenium_timeout']).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        time.sleep(config['page_load_delay'])

        # Cuộn trang nếu cần
        for _ in range(scroll_pauses):
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(scroll_delay)

        visible_text = driver.find_element(By.TAG_NAME, "body").text
        lines = [line.strip() for line in visible_text.split("\n") if line.strip()]

        text = " ".join(lines)

        return text, headers, None
    except Exception as e:
        error_msg = f"Selenium crawling error for {domain}: {e}"
        print(error_msg, file=sys.stderr)
        return text, headers, error_msg
# Phần lấy các Features
def get_ip_addresses(domain_name):
    ipV4 = []
    ipV6 = []
    try:
        ipV4_records = dns.resolver.resolve(domain_name, 'A')
        ipV4 = sorted([ip.to_text() for ip in ipV4_records])
    except Exception as e:
        print(f"Không tìm được IPV4 {domain_name}: {e}", file=sys.stderr)

    try:
        ipV6_records = dns.resolver.resolve(domain_name, 'AAAA')
        ipV6 = sorted([ip.to_text() for ip in ipV6_records])
    except Exception as e:
        print(f"Không tìm được IPV6 {domain_name}: {e}")
    return ipV4, ipV6

def get_dns_info(domain):
    dns_info = {
        "ttl": None,
        "a_records": [],
        "mx_records": [],
        "ns_records": [],
        "dns_fluxiness_score": None,
        "num_ips_last_week": None
    }

    #Config server gg và cloudfare
    resolver = dns.resolver.Resolver()
    resolver.nameservers = ['8.8.8.8', '1.1.1.1']
    resolver.timeout = 2
    resolver.lifetime = 5

    #Lấy tên A, mail, ns
    record_types = ['A', 'MX', 'NS']
    for record_type in record_types:
        try:
            answers = resolver.resolve(domain, record_type)
            if record_type == 'A':
                dns_info["a_records"] = sorted([rdata.address for rdata in answers])
                if hasattr(answers, 'rrset') and hasattr(answers.rrset, 'ttl'):
                    dns_info["ttl"] = answers.rrset.ttl
            elif record_type == 'MX':
                mx_data = sorted([(rdata.preference, rdata.exchange.to_text(omit_final_dot=True)) for rdata in answers])
                dns_info["mx_records"] = [f"{pref} {exch}." for pref, exch in mx_data]
            elif record_type == 'NS':
                dns_info["ns_records"] = sorted([rdata.target.to_text(omit_final_dot=True) + "." for rdata in answers])

        except (dns.resolver.NoAnswer, dns.resolver.NXDOMAIN) as e:
            print(f"[{record_type} record] {domain}: Not found ({type(e).__name__}).", file=sys.stderr)
        except (dns.resolver.Timeout, dns.resolver.NoNameservers) as e:
            print(f"[{record_type} record error] {domain}: {e}", file=sys.stderr)
        except Exception as e:
            print(f"[{record_type} record general error] {domain}: {e}", file=sys.stderr)

    if dns_info["a_records"]:
        dns_info["dns_fluxiness_score"] = len(set(dns_info["a_records"]))
    return dns_info

def get_ip_enrichment_info(target_ip):
    enrichment_info = {
        "as_number": None,
        "is_ip_in_domain": None,
        "is_reverse_dns_valid": None,
        "reverse_ptr": "Not found"
    }

    # Kiểm tra xem có IP hợp lệ được cung cấp không
    if not target_ip or not isinstance(target_ip, str):
        print(f"Warning: No valid target IP provided for enrichment lookup.")
        return enrichment_info

    try:
        # ipwhois hoạt động với cả IPv4 và IPv6
        ip_obj = ipwhois.IPWhois(target_ip)
        # Thêm timeout và retry cho RDAP lookup để tăng độ tin cậy
        result = ip_obj.lookup_rdap(depth=1, retry_count=2, timeout=10)

        if result:
            enrichment_info["as_number"] = result.get('asn')
            enrichment_info["is_ip_in_domain"] = result.get('network') is not None

            reverse_name = result.get('name')
            if not reverse_name and 'objects' in result:
                 for key, obj_data in result['objects'].items():
                     contact_name = obj_data.get('contact', {}).get('name')
                     entity_name = None
                     if 'entities' in obj_data and isinstance(obj_data['entities'], list) and obj_data['entities']:
                          entity_name = obj_data['entities'][0].get('contact', {}).get('name')

                     reverse_name = contact_name or entity_name
                     if reverse_name:
                         break

            if reverse_name:
                 enrichment_info["reverse_ptr"] = reverse_name
                 enrichment_info["is_reverse_dns_valid"] = True
                 print(f"Info: Found reverse DNS via RDAP for {target_ip}: {reverse_name}")
            else:
                 enrichment_info["reverse_ptr"] = "Not found"
                 enrichment_info["is_reverse_dns_valid"] = False
                 print(f"Info: RDAP did not provide reverse DNS for {target_ip}. Attempting socket lookup.")
                 try:
                    original_timeout = socket.getdefaulttimeout()
                    socket.setdefaulttimeout(5)
                    hostname, _, _ = socket.gethostbyaddr(target_ip)
                    socket.setdefaulttimeout(original_timeout)
                    enrichment_info["reverse_ptr"] = hostname
                    enrichment_info["is_reverse_dns_valid"] = True
                    print(f"Info: Found reverse DNS via socket for {target_ip}: {hostname}")
                 except socket.herror:
                    print(f"Info: No reverse DNS found via socket for {target_ip}.")
                 except socket.timeout:
                     print(f"Error: Socket gethostbyaddr timed out for {target_ip}.")
                     socket.setdefaulttimeout(original_timeout)
                 except Exception as e_sock:
                    print(f"Error during socket gethostbyaddr for {target_ip}: {e_sock}")
                    socket.setdefaulttimeout(original_timeout)

        else:
            print(f"Warning: IPWhois lookup (RDAP) for {target_ip} returned no result. Attempting socket reverse DNS.")
            try:
                original_timeout = socket.getdefaulttimeout()
                socket.setdefaulttimeout(5)
                hostname, _, _ = socket.gethostbyaddr(target_ip)
                socket.setdefaulttimeout(original_timeout)
                enrichment_info["reverse_ptr"] = hostname
                enrichment_info["is_reverse_dns_valid"] = True
                print(f"Info: Found reverse DNS via socket for {target_ip}: {hostname}")
            except socket.herror:
                print(f"Info: No reverse DNS found via socket for {target_ip}.")
                enrichment_info["reverse_ptr"] = "Not found"
                enrichment_info["is_reverse_dns_valid"] = False
            except socket.timeout:
                print(f"Error: Socket gethostbyaddr timed out for {target_ip}.")
                socket.setdefaulttimeout(original_timeout)
            except Exception as e_sock:
                print(f"Error during socket gethostbyaddr for {target_ip}: {e_sock}")
                socket.setdefaulttimeout(original_timeout)

    except ipwhois.exceptions.IPDefinedError as e:
         print(f"Warning: IPWhois defined error for {target_ip}: {e}")
    except ipwhois.exceptions.ASNRegistryError as e:
         print(f"Warning: IPWhois ASN registry error for {target_ip}: {e}")
    except ipwhois.exceptions.WhoisRateLimitError as e:
         print(f"CRITICAL: IPWhois Rate Limit Hit for {target_ip}: {e}. Consider adding delays.")
         time.sleep(5) # Sleep nếu bị rate limit
    except requests.exceptions.Timeout:
        print(f"Error: IPWhois lookup (RDAP) timed out for {target_ip}.")
    except requests.exceptions.RequestException as e_req:
         print(f"Error: Network error during IPWhois lookup for {target_ip}: {e_req}")
    except Exception as e_ipw_generic:
        print(f"Error during IP enrichment processing for {target_ip}: {e_ipw_generic} ({type(e_ipw_generic).__name__})")
    finally:
        socket.setdefaulttimeout(None)
    return enrichment_info

def analyze_html(domain):
    results = {
        "num_links": 0,
        "num_scripts": 0,
        "num_iframes": 0,
        "has_meta_refresh": False
    }

    if not isinstance(domain, str) or not domain.strip():
        print("Warning: Invalid or empty domain provided for HTML analysis.")
        return results

    urls_to_try = [f"http://{domain}", f"https://{domain}"]

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.212 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
        'Connection': 'keep-alive'
    }

    html_content, final_url = None, None

    for i, url in enumerate(urls_to_try):
        try:
            resp = requests.get(url, headers=headers, timeout=15, allow_redirects=True)
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "").lower()
            if "html" in content_type:
                html_content = resp.text
                final_url = resp.url
                break
            else:
                print(f"[WARN] Non-HTML Content-Type: {content_type}")

        except requests.exceptions.Timeout:
            print(f"[TIMEOUT] Timeout while connecting to {url}")
        except requests.exceptions.SSLError as e:
            print(f"[SSL ERROR] {url}: {e}")
        except requests.exceptions.ConnectionError as e:
            print(f"[CONNECTION ERROR] {url}: {e}")
        except requests.exceptions.HTTPError as e:
            print(f"[HTTP ERROR] {url}: {e}")
        except requests.exceptions.RequestException as e:
            print(f"[REQUEST ERROR] {url}: {e}")

        if i == 0:
            time.sleep(0.5)

    if not html_content:
        print(f"[FAILURE] Unable to retrieve valid HTML content from {domain}")
        return results

    try:
        soup = BeautifulSoup(html_content, "html.parser")
        results["num_links"] = len(soup.find_all("a", href=True))
        results["num_scripts"] = len(soup.find_all("script"))
        results["num_iframes"] = len(soup.find_all("iframe"))
        results["has_meta_refresh"] = bool(
            soup.find("meta", attrs={"http-equiv": lambda x: x and x.lower() == "refresh"})
        )
    except Exception as e:
        print(f"[PARSING ERROR] Failed analyzing HTML for {final_url or domain}: {e}")

    return results

#Hàm scrape để gọi
def scraper_single_domain(domain_name, config, driver):
    from typing import Any

    clean_domain_for_path = domain_name.replace("http://", "").replace("https://", "").split('/')[0].lower()

    output_domain_folder = os.path.join(config['output_base_path'], clean_domain_for_path)
    error_json_path = os.path.join(config['error_base_path'], f"{clean_domain_for_path}.json")
    output_json_path = os.path.join(output_domain_folder, f"{clean_domain_for_path}.json")

    if os.path.exists(output_json_path):
        all_data = json.load(open(output_json_path, encoding="utf-8-sig"))
    elif os.path.exists(error_json_path):
        all_data = json.load(open(error_json_path, encoding="utf-8-sig"))
    else:
        domain_url_to_crawl = domain_name
        if not domain_url_to_crawl.startswith("http://") and not domain_url_to_crawl.startswith("https://"):
            domain_url_to_crawl = "https://" + domain_url_to_crawl

        # Cấu trúc file JSON
        all_data = {
            "domain": clean_domain_for_path,
            "text": None,
            "headers": {},
            "ip": {
                "ipV4": [],
                "ipV6": [],
                "as_number": None,
                "is_ip_in_domain": None,
                "is_reverse_dns_valid": None,
                "reverse_ptr": None
            },
            "dns": None,
            "content": dict[str, Any] | None,
            "errors": []
        }

        # 1. Content và Header
        if driver:
            try:
                text_lines, headers_dict, selenium_error = get_content_and_headers(driver ,domain_url_to_crawl,config)
                all_data["text"] = text_lines
                all_data["headers"] = headers_dict
                if selenium_error:
                    all_data["errors"].append(f"Selenium/Content Fetch: {selenium_error}")
            except Exception as e:
                err_msg = f"Selenium/Content Fetch General Error for {domain_url_to_crawl}: {str(e)}"
                all_data["errors"].append(err_msg)
                if "error" not in all_data["headers"]: all_data["headers"]["error"] = err_msg
                if all_data["text"] is None: all_data["text"] = ""  # Đảm bảo text là chuỗi
                # print(f"Lỗi crawl content header {domain_name}: {e}", file=sys.stderr)
        else:
            err_msg = "Selenium/Content Fetch: Failed to setup WebDriver."
            all_data["errors"].append(err_msg)
            all_data["headers"] = {"error": err_msg}
            all_data["text"] = []

        # 2. IP
        primary_ip_for_lookups = None
        try:
            ipv4, ipv6 = get_ip_addresses(clean_domain_for_path)

            # Xác định IP chính để làm giàu và (ưu tiên IP đầu tiên của danh sách IPv4 không trống)
            if ipv4:  # Kiểm tra xem ipv4 có rỗng không
                primary_ip_for_lookups = ipv4[0]
            elif ipv6:  # Nếu không có IPv4 thì chọn IPv6
                primary_ip_for_lookups = ipv6[0].split('%')[0]

            # Kiểm tra nếu primary_ip_for_lookups hợp lệ trước khi thực hiện enrichment
            if primary_ip_for_lookups:
                try:
                    time.sleep(0.5)
                    enrichment_info = get_ip_enrichment_info(primary_ip_for_lookups)

                    # Cập nhật thông tin IP vào all_data
                    all_data["ip"].update({
                        "ipV4": ipv4,
                        "ipV6": ipv6,
                        "as_number": enrichment_info.get("as_number", None),
                        "is_ip_in_domain": enrichment_info.get("is_ip_in_domain", None),
                        "is_reverse_dns_valid": enrichment_info.get("is_reverse_dns_valid", None),
                        "reverse_ptr": enrichment_info.get("reverse_ptr", None)
                    })
                except Exception as e:
                    err_msg = f"IP Enrichment ({primary_ip_for_lookups}): {str(e)}"
                    all_data["errors"].append(err_msg)
                    # print(f"Error getting IP enrichment for {primary_ip_for_lookups}: {e}", file=sys.stderr)
            else:
                # Nếu không có IP hợp lệ, cập nhật các trường với giá trị null
                all_data["ip"].update({
                    "ipV4": ipv4,
                    "ipV6": ipv6,
                    "as_number": None,
                    "is_ip_in_domain": None,
                    "is_reverse_dns_valid": None,
                    "reverse_ptr": None
                })
                # print(f"Ko có IP {clean_domain_for_path}.", file=sys.stderr)

        except Exception as e:
            all_data["errors"].append(f"IP Address Lookup ({clean_domain_for_path}): {str(e)}")
            # print(f"Lỗi IP {clean_domain_for_path}: {e}", file=sys.stderr)

        # 4. DNS
        try:
            all_data["dns"] = get_dns_info(clean_domain_for_path)
        except Exception as e:
            all_data["errors"].append(f"DNS Info ({clean_domain_for_path}): {str(e)}")
            # print(f"Lỗi DNS {clean_domain_for_path}: {e}", file=sys.stderr)

        # 7. Phân tích html
        try:
            all_data["content"] = analyze_html(clean_domain_for_path)
            if isinstance(all_data["content"], dict) and all_data["content"].get("error"):
                all_data["errors"].append(f"HTML Analysis ({clean_domain_for_path}): {all_data['html_analysis']['error']}")
        except Exception as e:
            err_msg = f"HTML Analysis ({clean_domain_for_path}) General Error: {str(e)}"
            all_data["errors"].append(err_msg)
            # print(f"Error getting HTML analysis for {clean_domain_for_path}: {e}", file=sys.stderr)
            all_data["content"] = {"error": str(e)}

    #Thêm cờ để check lỗi crawl
    flags = ["Ok", "Err", "Ambiguous"]

    text_lines = all_data["text"]
    checker = check_content(text_lines)
    log_file = config["error_base"]

    if checker == "blank" or checker == "short" :
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{domain_name} {checker}\n")
        print(f"{domain_name} content ngắn/rỗng: {len(all_data['text'])}")
        try:
            os.makedirs(os.path.dirname(error_json_path), exist_ok=True)
            with open(error_json_path, "w", encoding="utf-8") as f:
                json.dump(all_data, f, ensure_ascii=False, indent=4, default=str)
        except Exception as e:
            print(f"Lỗi lưu {error_json_path}: {e}", file=sys.stderr)
        return flags[2], all_data

    if checker:
        print("content lỗi")
        try:
            os.makedirs(os.path.dirname(error_json_path), exist_ok=True)
            with open(error_json_path, "w", encoding="utf-8") as f:
                json.dump(all_data, f, ensure_ascii=False, indent=4, default=str)
        except Exception as e:
            print(f"Lỗi lưu {error_json_path}: {e}", file=sys.stderr)
        return flags[1], all_data

    try:
        os.makedirs(output_domain_folder, exist_ok=True)
        with open(output_json_path, "w", encoding="utf-8-sig") as f:
            json.dump(all_data, f, ensure_ascii=False, indent=4, default=str)
    except Exception as e:
        print(f"Lỗi lưu {output_json_path}: {e}", file=sys.stderr)
    return flags[0], all_data

def scrape_multiple_domains(domain_list, config):
    driver = setup_driver(config)
    driver.set_page_load_timeout(config.get("page_load_timeout", 30))

    results = {}

    if not driver:
        return results

    try:
        for i, domain_name in enumerate(domain_list):
            print(f"\033[94mĐang xử lý domain: {domain_name}\033[0m")
            try:
                status, data = scraper_single_domain(domain_name, config, driver)
                results[domain_name] = {"status": status, "data": data}
            except Exception as e:
                error_data = {
                    "domain": domain_name.replace("http://", "").replace("https://", "").split('/')[0].lower(),
                    "text": "", "headers": {}, "ip": {}, "dns": None, "content": None,
                    "errors": [f"Outer scraper exception: {str(e)}"]
                }
                results[domain_name] = {"status": "Err", "data": error_data}
                # Cố gắng lưu file lỗi nếu scraper bị crash
                clean_domain_for_path = domain_name.replace("http://", "").replace("https://", "").split('/')[0].lower()
                error_json_path = os.path.join(config['error_base_path'], f"{clean_domain_for_path}.json")
                try:
                    os.makedirs(config['error_base_path'], exist_ok=True)
                    with open(error_json_path, "w", encoding="utf-8") as f:
                        json.dump(error_data, f, ensure_ascii=False, indent=4, default=str)
                except Exception as e_save:
                    print(f"Failed to save crash log for {domain_name} to {error_json_path}: {e_save}", file=sys.stderr)
    finally:
        if driver:
            driver.quit()
    return results

def scraper(domain_list, config):
    domains_per_driver = config.get("domains_per_driver", 4)
    domain_chunks = [domain_list[i:i + domains_per_driver] for i in range(0, len(domain_list), domains_per_driver)]
    max_workers = len(domain_list)/domains_per_driver

    all_results = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(scrape_multiple_domains, chunk, config) for chunk in domain_chunks]

        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            all_results.update(result)

    return all_results

if __name__ == "__main__":
    config = load_config()

    os.makedirs(config['output_base_path'], exist_ok=True)
    os.makedirs(config['error_base_path'], exist_ok=True)

    if len(sys.argv) > 1:
        input_arg = sys.argv[1]
        if os.path.isfile(input_arg):
            print(f"Reading domains from file: {input_arg}")
            with open(input_arg, 'r') as f:
                domains_to_process = [line.strip() for line in f if line.strip()]
        else:
            domains_to_process = [d.strip() for d in input_arg.split(',') if d.strip()]
    else:
        domains_to_process = [
            "google.com",
            "vnexpress.net",
            "youtube.com",
            "facebook.com",
            "wikipedia.org",
            "github.com",
            "microsoft.com",
            "amazon.com",
            "fpt.com.vn",
            "vtv.vn",
            "thanhnien.vn",
            "tuoitre.vn",
            "nonexistentdomain123xyzabc.org",
            "example.com",
            "ietf.org"
        ]

    all_results = scraper(domains_to_process, config)

    first_key = next(iter(all_results))
    print("Phần tử đầu tiên của all_results:")
    print(f"Domain: {first_key}, Value: {all_results[first_key]}")