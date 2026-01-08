Dự án này được thiết kế để thu thập thông tin chi tiết về một danh sách các tên miền, bao gồm nội dung trang web, header HTTP, thông tin IP, DNS, và cấu trúc HTML. Sau đó, nó sử dụng các mô hình Machine Learning (một mô hình Transformer tùy chỉnh có tên QuadraKill và một mô hình XGBoost dự phòng) để dự đoán xem một tên miền có khả năng là "black" (độc hại/phishing) hay "clean" (an toàn).

## Mục lục

1.  [Tổng quan Flow Code](#tổng-quan-flow-code)
2.  [Yêu cầu cài đặt](#yêu-cầu-cài-đặt)
3.  [Cấu hình](#cấu-hình)
4.  [Cách chạy](#cách-chạy)
    *   [Truyền tên miền](#truyền-tên-miền)
    *   [Chạy qua Bash](#chạy-qua-bash)
5.  [Output của chương trình](#output-của-chương-trình)
6.  [Lưu ý quan trọng](#lưu-ý-quan-trọng)

## Tổng quan Flow Code

Hệ thống được chia thành nhiều module, mỗi module thực hiện một nhiệm vụ cụ thể:

1.  **`main.py`**:
    *   Điểm khởi đầu của ứng dụng.
    *   Đọc danh sách tên miền từ một file đầu vào.
    *   Gọi module `Predictor` để thực hiện phân tích và dự đoán.

2.  **`Config_Loader.py`**:
    *   Đơn giản tải các cấu hình từ file `config.yaml`.

3.  **`Scraper.py`**:
    *   Chịu trách nhiệm thu thập dữ liệu thô từ mỗi tên miền.
    *   Sử dụng `undetected_chromedriver` (một phiên bản Selenium tùy chỉnh) để tải trang web, lấy nội dung text và header HTTP.
    *   Thực hiện các truy vấn DNS (A, AAAA, MX, NS records).
    *   Thu thập thông tin IP (AS number, reverse DNS).
    *   Phân tích cấu trúc HTML cơ bản (số lượng link, script, iframe).
    *   Lưu trữ dữ liệu thu thập được dưới dạng file JSON.
    *   Có khả năng chạy song song nhiều trình duyệt để tăng tốc độ thu thập.

4.  **`Content_Checker.py`**:
    *   Một module phụ trợ, kiểm tra nhanh nội dung text thu thập được từ `Scraper` để phát hiện các trang lỗi phổ biến (404, site can't be reached, private connection,...), trang quá ngắn hoặc trống.

5.  **`Embedder.py`**:
    *   Xử lý dữ liệu thô từ `Scraper`.
    *   Làm sạch văn bản (text content, headers).
    *   Sử dụng API của OpenAI (`text-embedding-3-small`) để tạo vector embedding cho tên miền, headers, và nội dung text.
    *   Lưu các embedding này dưới dạng file `.pkl` để tái sử dụng.
    *   Nếu quá trình scrape hoặc embedding gặp lỗi, domain đó sẽ được đánh dấu để xử lý bởi mô hình dự phòng.

6.  **`Quadrakill_Processor.py`**:
    *   Chuẩn bị dữ liệu đầu vào cho các mô hình Machine Learning.
    *   Gọi `Embedder` để lấy embeddings và dữ liệu scrape.
    *   Trích xuất các features thủ công (hand-crafted features) từ dữ liệu JSON (ví dụ: độ dài tên miền, số lượng subdomain, thông tin từ DNS, HTML,...).
    *   Sử dụng một `preprocessor` (thường là `StandardScaler` hoặc tương tự, được load từ file) để chuẩn hóa các features thủ công.
    *   Phân loại các domain thành hai nhóm:
        *   `processed_results`: Các domain có đủ dữ liệu (embeddings và features) cho mô hình QuadraKill.
        *   `error_results`: Các domain không lấy được embeddings nhưng vẫn có thể trích xuất features cho mô hình XGBoost.

7.  **`Predictor.py`**:
    *   Điều phối quá trình dự đoán.
    *   Tải mô hình `QuadraKill` (từ file checkpoint `.pt` của PyTorch) và mô hình `XGBoost` (từ file `.json` hoặc `.ubj`).
    *   Với các domain trong `processed_results`:
        *   Đưa embeddings (domain, headers, content) và features đã xử lý vào mô hình `QuadraKill`.
        *   In ra kết quả dự đoán (black/clean) và xác suất.
    *   Với các domain trong `error_results`:
        *   Đưa features đã xử lý vào mô hình `XGBoost`.
        *   In ra kết quả dự đoán (black/clean) và xác suất.
    *   Có chức năng `check_domain_in_training_sets` (có thể được comment lại) để kiểm tra xem domain có trong tập huấn luyện hay không (dùng cho mục đích debug/thông tin).

8.  **`Model/QuadraKill.py`** (file này không được cung cấp nhưng được tham chiếu):
    *   Chứa định nghĩa kiến trúc của mô hình PyTorch `QuadraKill`. Đây là một mô hình deep learning có khả năng xử lý đồng thời cả dữ liệu text (thông qua embeddings) và dữ liệu dạng bảng (features thủ công).

## Yêu cầu cài đặt

1.  **Python**: Phiên bản 3.8 trở lên.
2.  **Google Chrome**: Cần cài đặt trình duyệt Google Chrome để `undetected_chromedriver` hoạt động.
3.  **Thư viện Python**: Cài đặt các thư viện cần thiết bằng cách chạy:
    ```bash
    pip install -r requirements.txt
    ```
    Cần đảm bảo file `requirements.txt` đã có (tránh việc mất mát file khi pull về)

## Cấu hình

Tất cả các cấu hình quan trọng được quản lý trong file `config.yaml`. Bạn cần tùy chỉnh file này trước khi chạy để phù hợp với mục đích sử dụng và công năng. Các mục quan trọng:

*   `API_KEY`: API key của bạn cho OpenAI (dùng để tạo embeddings).
*   `output_base_path`: Đường dẫn đến thư mục lưu trữ output (JSON, embeddings) cho các domain xử lý thành công.
*   `error_base_path`: Đường dẫn đến thư mục lưu trữ output (JSON) cho các domain gặp lỗi khi scrape.
*   `error_base`: Đường dẫn đến file log các domain có nội dung ngắn/rỗng.
*   `model_repo`: Đường dẫn đến thư mục chứa các file model.
*   `quadrakill`: Tên file của mô hình QuadraKill (ví dụ: `quadrakill_model.pt`).
*   `xg_base`: Tên file của mô hình XGBoost (ví dụ: `xgboost_model.json`).
*   `preprocessor_path`: Tên file của preprocessor đã được huấn luyện (ví dụ: `preprocessor.pkl`).
*   `driver`: Các tùy chọn cho Selenium driver (headless, user_agent, log_level).
*   `max_token`: Số token tối đa cho nội dung text khi tạo embedding.
*   `domains_per_driver`: Số domain xử lý trên một instance của WebDriver trước khi khởi động lại (giúp quản lý bộ nhớ).
*   `batch_size`: Số lượng domain xử lý trong một batch bởi `Predictor`.

**Ví dụ `config.yaml`:**
```yaml
output_base_path: "Data"
error_base_path: "Error"
input_base: "Domains.txt"
chromedriver_path: "chromedriver.exe"
ipinfo_token: "c5837b8b7fc6f0"
error_base: "Error.txt"
API_KEY: "..." #Cần tự mua key

#Các model
model_repo: "Model"
preprocessor_path: "quadra_preprocessor.pkl"
xg_base: "xgboost_model.json"
lgbm_base: "lightgbm_model.txt"
quadrakill: "ckpt_Emb_Normal.pt"
device: "cpu"

#Cấu hình driver
driver:
  headless: true
  user_agent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/90.0.4430.212 Safari/537.36"
  log_level: 3
#Cấu hình scraper
selenium_timeout: 3
scroll_pauses: 2
scroll_delay: 0.3
retry_delay: 2
max_retries: 3
page_load_delay: 1
batch_size: 16
domains_per_driver: 4
#time out mặc định của selenium là 120s, giảm đi cho nhanh
page_load_timeout: 30

#Cấu hình cho emb
max_token: 8000
tokenizer_encoding: cl100k_base
```

## Cách chạy

### Truyền tên miền

Chương trình nhận đầu vào là một file text, mỗi dòng chứa một tên miền cần phân tích.

Ví dụ, tạo file `domains.txt` với nội dung:
```text
google.com
vnexpress.net
this-is-a-fake-domain-example.com
example-phishing-site.xyz
```
### Chạy qua Bash
Sau khi đã cài đặt và cấu hình, chạy chương trình từ thư mục gốc của dự án bằng lệnh:
```bash
  python main.py path/to/your/domains.txt
```
Ví dụ:
```bash
  python main.py domains.txt
```
## Output của chương trình

### Console Output:
*   Hiển thị tiến trình xử lý các domain và các chunk (batch) domain.
*   In ra kết quả dự đoán cho mỗi domain, ví dụ:
    ```
    Đang xử lý domain: google.com
    Kết quả clean : google.com                     xác suất: 99.80%

    Đang xử lý domain: example-phishing-site.xyz
    Kết quả black : example-phishing-site.xyz      xác suất: 85.20%

    Đang xử lý domain: nonexistentsite12345.com
    - nonexistentsite12345.com: XGBoost dự đoán clean với xác suất 70.50%
    ```
*   Các thông báo lỗi hoặc cảnh báo trong quá trình xử lý (nếu có).

### File Output:
Chương trình sẽ tạo ra các file và thư mục dựa trên cấu hình trong `config.yaml`.

*   **Dữ liệu scrape và embeddings thành công:**
    *   Thư mục: `config['output_base_path']/<domain_name_cleaned>/`
        *   `config['output_base_path']/<domain_name_cleaned>/<domain_name_cleaned>.json`: File JSON chứa tất cả dữ liệu thô thu thập được (nội dung text, headers HTTP, thông tin IP, thông tin DNS, kết quả phân tích HTML cơ bản).
        *   `config['output_base_path']/<domain_name_cleaned>/domain.pkl`: File pickle chứa vector embedding của chỉ tên miền.
        *   `config['output_base_path']/<domain_name_cleaned>/headers.pkl`: File pickle chứa vector embedding của tên miền kết hợp với thông tin headers HTTP.
        *   `config['output_base_path']/<domain_name_cleaned>/content.pkl`: File pickle chứa vector embedding của tên miền kết hợp với nội dung text đã được làm sạch của trang web.

*   **Dữ liệu scrape lỗi hoặc không đầy đủ:**
    *   Thư mục: `config['error_base_path']/`
        *   `config['error_base_path']/<domain_name_cleaned>.json`: File JSON chứa dữ liệu thu thập được (nếu có) và danh sách các lỗi gặp phải trong quá trình scrape đối với những domain không thể xử lý hoàn chỉnh hoặc bị `Content_Checker` đánh dấu là có vấn đề (ví dụ: trang trống, trang lỗi).

*   **Log các domain có nội dung không hợp lệ:**
    *   File: `config['error_base']` (ví dụ: `Error.txt` dựa trên config ví dụ của bạn)
        *   Một file text liệt kê các tên miền mà `Content_Checker` xác định là có nội dung quá ngắn, trống rỗng, hoặc là các trang lỗi phổ biến.

## Lưu ý quan trọng

1.  **API Key OpenAI**: Bạn *bắt buộc* phải có API key hợp lệ từ OpenAI và đảm bảo tài khoản của bạn có đủ credit để sử dụng dịch vụ tạo embeddings (`text-embedding-3-small`). Nếu không có key hoặc hết credit, module `Embedder.py` sẽ không thể tạo embeddings và các domain đó có thể sẽ được chuyển sang xử lý bởi mô hình XGBoost (nếu có thể trích xuất features) hoặc báo lỗi.
2.  **Mô hình và Preprocessor đã huấn luyện**: Các file model (`config['quadrakill']`, `config['xg_base']`) và file preprocessor (`config['preprocessor_path']`) phải tồn tại ở các đường dẫn được khai báo trong `config.yaml`. Đây là các thành phần đã được huấn luyện trước và cần thiết cho quá trình dự đoán.
3.  **`undetected_chromedriver` và Google Chrome**:
    *   Thư viện `undetected_chromedriver` được sử dụng để cố gắng tránh bị các trang web phát hiện là bot. Nó sẽ tự động tải về phiên bản ChromeDriver tương thích với trình duyệt Google Chrome đã được cài đặt trên máy của bạn.
    *   Đôi khi, cache của `undetected_chromedriver` có thể gây ra lỗi (ví dụ: lỗi `WinError 183` trên Windows - "Cannot create a file when that file already exists"). Code trong `Scraper.py` có cơ chế cố gắng dọn dẹp cache này. Tuy nhiên, nếu sự cố vẫn tiếp diễn, bạn có thể cần xóa thủ công thư mục cache:
        *   Trên Windows: `%APPDATA%\undetected_chromedriver`
        *   Trên Linux/macOS: `~/.undetected_chromedriver`
4.  **Chế độ Headless của Trình duyệt**: Mặc định, `Scraper.py` chạy trình duyệt ở chế độ headless (không hiển thị giao diện cửa sổ trình duyệt) để tiết kiệm tài nguyên và phù hợp cho việc chạy tự động. Bạn có thể thay đổi cài đặt này trong `config.yaml` (sửa `driver.headless: false`) nếu muốn quan sát trực tiếp quá trình scrape để debug.
5.  **Tính chính xác của Đường dẫn File**: Tất cả các đường dẫn file và thư mục được định nghĩa trong `config.yaml` (ví dụ: `output_base_path`, `model_repo`, v.v.) là cực kỳ quan trọng. Hãy đảm bảo rằng các đường dẫn này là chính xác và chương trình có quyền đọc/ghi cần thiết vào các vị trí đó.
6.  **Thời gian xử lý**: Quá trình thu thập dữ liệu (scrape) và tạo embeddings có thể tốn nhiều thời gian, đặc biệt khi xử lý một danh sách lớn các tên miền. Hệ thống sử dụng `ThreadPoolExecutor` trong `Scraper.py` để chạy nhiều tác vụ scrape song song và xử lý domain theo từng `batch_size` trong `Predictor.py` nhằm tối ưu hóa hiệu suất.
7.  **Cơ chế Xử lý Lỗi và Dự phòng**: Hệ thống được thiết kế để cố gắng xử lý càng nhiều domain càng tốt. Nếu một domain gặp lỗi nghiêm trọng trong quá trình scrape hoặc không thể tạo được embeddings cần thiết cho mô hình `QuadraKill`, nó sẽ được chuyển sang xử lý bởi mô hình `XGBoost` (nếu vẫn có thể trích xuất các features thủ công từ dữ liệu thu thập được).
8.  **Yêu cầu Tài nguyên Hệ thống**: Việc chạy nhiều instance trình duyệt song song (được kiểm soát bởi `max_workers` trong `Scraper.py`, ngầm tính dựa trên `domains_per_driver` và tổng số domain) có thể tiêu tốn đáng kể tài nguyên CPU và RAM. Hãy cân nhắc điều chỉnh các tham số `domains_per_driver` và `batch_size` trong `config.yaml` để phù hợp với cấu hình máy của bạn.