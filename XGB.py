import os
import json
import pandas as pd
import math
import numpy as np
from collections import Counter
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import xgboost as xgb
import warnings
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

black_words = [
    "porn", "xxx", "boobs", "nude", "sex", "adult", "cam", "webcam", "live", "milf", "teen", "anal", "bdsm",
    "hentai", "lesbian", "gay", "fetish", "creampie", "hardcore", "pussy", "dildo", "strip", "escort", "pornhub",
    "xvideos", "redtube", "bet", "casino", "win", "lotto", "jackpot", "poker", "slots", "betting", "stake", "crypto",
    "bitcoin", "blockchain", "ethereum", "forex", "trading", "binary", "invest", "money", "rich", "profit", "bonus",
    "update", "verify", "security", "login", "account", "support", "download", "install", "alert", "warning", "system",
    "firewall", "malware", "protection", "secure", "bank", "paypal", "unlock", "recovery", "free", "gift", "prize",
    "winner", "offer", "deal", "freegift", "promo", "discount", "coupon", "sale", "cheap", "limited", "exclusive",
    "now", "urgent", "winbig", "instant", "redeem", "xyz", "top", "vip", "pro", "online", "info", "click", "store", "fun",
    "icu", "link", "website", "page", "trade", "shop", "love", "party", "wtf", "sexy", "host", "tech", "cloud", "media",
    "tube", "stream", "video", "app", "mobi", "site", "biz", "date", "review", "space", "tk", "ga", "cf", "gq", "hotsex",
    "adultfriend", "camgirl", "livechat", "erotic", "horny", "one-night", "sexchat", "hooker", "meetsex",
    "naked", "pornstars", "spicy", "singles", "fap", "flirt", "nudegirls", "nudes", "stripchat", "camshow",
    "betonline", "bet365", "fastcash", "casinogames", "slotmachine", "spinwin", "cryptobets", "gambling", "earncash", "freemoney",
    "virus", "hacker", "ransom", "infected", "trojan", "identitycheck", "yourbank", "resetpassword", "emailverify",
    "lockedaccount", "vpnsecure", "devicealert", "confirmemail", "verifylogin", "phishalert", "secureportal", "resetlink", "documentupdate", "databreach",
    "getfree", "only1day", "limiteddeal", "hurryup", "massiveoffer", "grabnow", "freesample", "promocode", "bigdiscount",
    "flashsale", "bigdeal", "instantgift", "winfree", "joinfree", "justforyou", "hurrydeal", "clickwin", "0dollar", "winiphone",
    "webpage", "onlineshop", "lowprice", "supercheap", "instantsale", "grabdeal", "fastservice", "clickbuy", "digitalpromo",
    "autobuy", "smartbuy", "freehosting", "videoplayer", "cheapdeal", "appzone", "cloudapp", "mediahub", "shopzone",
    "webcamera", "adultdating", "webgirls", "findsex", "nightcams", "naughty", "findlover", "datingmatch", "spicydate",
    "bigtits", "hotdating", "sexvideos",
    "người lớn", "phim sex", "ảnh sex", "clip sex", "địt", "lồn", "bướm", "cu", "gái", "gái gọi", "trai", "tìm bạn", "tình dục",
    "hàng nóng", "lộ hàng", "kheo hàng", "quay lén", "địt lén", "thủ dâm", "đồng tính", "les", "livestream",
    "chat sex", "gọi tình", "nhạy cẩm", "dâm đãng", "cờ bạc", "cá cược", "đánh bạc", "đánh bài", "kiếm tiền",
    "sồng bạc", "xổ số", "lô đề", "vietlott", "số cầu", "dự đoán", "tài xỉu", "bầu cua", "xóc đĩa", "game bài", "bài tiến lên",
    "bóng đá", "tỷ lệ bóng đá", "kèo nhà cái", "nhà cái", "cầu đỏ", "trúng thưởng", "quay hũ", "nổ hũ", "đổi thưởng", "thẻ cào",
    "tài chính", "đầu tư", "làm giàu", "tiền ảo", "chứng khoán", "cổ phiếu", "ngoại hối",
    "vay tiền", "vay nhanh", "vay online", "app vay", "vay không thế chấp", "tín dụng", "tín dụng đen",
    "lợi nhuận", "lãi suất", "thu nhập", "việc làm", "việc làm online", "tuyển dụng", "bán thời gian",
    "bảo mật", "an ninh", "an toàn", "xác minh", "xác nhận", "kích hoạt", "đăng nhập", "tài khoản", "mật khẩu",
    "cập nhật", "thông báo", "cảnh báo", "hỗ trợ", "kỹ thuật", "tổng đài", "ngân hàng", "thanh toán", "chuyển khoản",
    "momo", "zalopay", "vnpay", "khôi phục", "đổi mật khẩu", "lấy lại mật khẩu", "tài khoản bị khóa", "khóa tài khoản",
    "sos", "khẩn cấp", "mã otp", "otp", "chứng minh nhân dân", "cccd", "cmnd", "thông tin", "thông tin cá nhân",
    "tải về", "cài đặt", "phần mềm", "ứng dụng", "tiện ích", "quét virus", "diệt virus", "bẻ khóa", "hack", "crack",
    "mã hóa", "ransomware", "miễn phí", "quà tặng", "tặng quà", "nhận quà", "phần thưởng", "giải thưởng", "trúng",
    "khuyến mãi", "giảm giá", "mã giảm giá", "voucher", "ưu đãi", "giá sốc", "giá rẻ", "siêu rẻ",
    "giới hạn", "duy nhất", "hôm nay", "đặc biệt", "độc quyền", "nhận tiền", "thẻ cào", "tham gia", "đăng ký",
    "ngày", "ngay lập tức", "gặp", "mua", "bán", "đặt hàng", "trực tuyến", "nhận", "bấm",
    "cửa hàng", "liên kết", "trang web", "tin tức", "cộng đồng", "diễn đàn", "dịch vụ", "tổng hợp", "hot"
]
common_tlds = {'com', 'org', 'net', 'gov', 'edu', "co"}
country_tlds = {
    'vn', 'uk', 'de', 'jp', 'fr', 'ca', 'au', 'cn', 'ru', 'kr',
    'it', 'br', 'in', 'pl', 'ua', 'ir', 'tr', 'tw', 'th', 'id',
    'hk', 'cz', 'sk', 'hu', 'ro', 'bg', 'by', 'rs', 'kz', 'sa',
    'ae', 'pk', 'bd'
}

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, message='.*pandas.*')

PATH_BLACK = "Emb/black"
PATH_CLEAN_MULTI = "Emb/clean/multi"
PATH_CLEAN_VN = "Emb/clean/vn"

RANDOM_STATE = 42

def entropy(s):
    if not s: return 0.0
    p, lns = Counter(s), float(len(s))
    return -sum(count/lns * math.log2(count/lns) for count in p.values())

def safe_get(data, keys, default=None):
    if not isinstance(keys, list):
        keys = [keys]
    temp = data
    for key in keys:
        if isinstance(temp, dict):
            temp = temp.get(key)
        if temp is None:
            return default
    return temp

def ip_to_binary_vector(ip_string):
    if pd.isna(ip_string) or not isinstance(ip_string, str):
        return [np.nan] * 32

    octets = ip_string.split('.')

    binary_vector = []
    for octet in octets:
        octet_int = int(octet)
        binary_octet = format(octet_int, '08b')
        binary_vector.extend([int(bit) for bit in binary_octet])
    return binary_vector if len(binary_vector) == 32 else [np.nan] * 32

def get_tld(domain):
    if pd.isna(domain) or not isinstance(domain, str) or '.' not in domain: return None
    parts = domain.split('.')
    if len(parts) < 2 or not parts[0]: return parts[-1].lower() if parts[-1] else None
    if len(parts) > 2 and len(parts[-2]) <= 3 and len(parts[-1]) == 2:
         return f"{parts[-2]}.{parts[-1]}".lower()
    return parts[-1].lower()

def count_black_words(s, words_list):
    if not isinstance(s, str): return 0
    s = s.lower()
    return sum(s.count(word) for word in words_list)

def get_domain_part(domain):
     if pd.isna(domain) or not isinstance(domain, str) or '.' not in domain: return domain
     parts = domain.split('.')
     if len(parts) < 2 or not parts[0]: return None
     tld = get_tld(domain)
     if tld and domain.endswith(f".{tld}"):
          domain_no_tld = domain[:-len(tld)-1]
          return domain_no_tld
     else:
          return parts[0] if len(parts) == 2 else '.'.join(parts[:-1])

def extract_features(df):
    features = pd.DataFrame()

    # Các features liên quan đến domain
    features['length'] = df['domain'].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
    features['num_subdomains'] = df['domain'].apply(lambda x: str(x).count('.') if pd.notna(x) else 0)
    features['num_dashes'] = df['domain'].apply(lambda x: str(x).count('-') if pd.notna(x) else 0)

    df_safe = df.copy()
    df_safe['tld'] = df_safe['domain'].apply(get_tld)
    df_safe['domain_part'] = df_safe['domain'].apply(get_domain_part)

    features['num_black_words_in_domain'] = df_safe['domain'].apply(lambda d: count_black_words(d, black_words))
    features['is_country_tld'] = df_safe['tld'].apply(lambda x: 1 if isinstance(x, str) and len(x) == 2 and x in country_tlds else 0)
    features['is_common_tld'] = df_safe['tld'].apply(lambda x: 1 if isinstance(x, str) and x in common_tlds else 0)
    features['entropy'] = df_safe['domain_part'].apply(lambda x: entropy(str(x)) if pd.notna(x) else 0)

    # Header Features
    if 'headers' in df.columns:
        df_safe['headers_lower'] = df_safe['headers'].apply(lambda h: {k.lower(): v for k, v in h.items()} if isinstance(h, dict) else {})
        features['has_security'] = df_safe['headers_lower'].apply(lambda h: 1 if isinstance(h, dict) and ('content-security-policy' in h or 'x-frame-options' in h) else 0)
        features['is_error_header'] = df_safe['headers'].apply(lambda h: 1 if isinstance(h, dict) and list(h.keys()) == ['error'] else 0) # Dùng df gốc vì kiểm tra key 'error'
        features['has_cookie'] = df_safe['headers_lower'].apply(lambda h: 1 if isinstance(h, dict) and 'set-cookie' in h else 0)
        features['has_cache_control'] = df_safe['headers_lower'].apply(lambda h: 1 if isinstance(h, dict) and 'cache-control' in h else 0)
    else:
        print("Lỗi header")

    # IP Features (liên quan đến ip và geo)
    if 'ip' in df.columns and 'geo' in df.columns:
        features['num_ipv4'] = df_safe['ip'].apply(lambda x: len(safe_get(x, 'ipV4', [])))
        features['num_ipv6'] = df_safe['ip'].apply(lambda x: len(safe_get(x, 'ipV6', [])))

        def get_first_ipv4_string(ip_data):
            ipv4_list = safe_get(ip_data, 'ipV4', [])
            if ipv4_list and isinstance(ipv4_list, list) and len(ipv4_list) > 0 and isinstance(ipv4_list[0], str):
                return ipv4_list[0]
            return None
        first_ipv4_strings = df_safe['ip'].apply(get_first_ipv4_string)
        binary_ip_vectors = first_ipv4_strings.apply(ip_to_binary_vector)
        ipv4_feature_names = [f'ipv4_bit_{i}' for i in range(32)]
        try:
            ipv4_df = pd.DataFrame(binary_ip_vectors.tolist(), index=df_safe.index, columns=ipv4_feature_names).astype(float)
        except Exception as e_ip_expand:
            print(f"Lỗi IP {e_ip_expand}")
            ipv4_df = binary_ip_vectors.apply(pd.Series)
            if ipv4_df.empty:
                 print("Lỗi ko có ipV4")
                 ipv4_df = pd.DataFrame(np.nan, index=df_safe.index, columns=ipv4_feature_names)
            else:
                 ipv4_df = ipv4_df.rename(columns={i: name for i, name in enumerate(ipv4_feature_names)})

            ipv4_df = ipv4_df[ipv4_feature_names]
            ipv4_df = ipv4_df.astype(float)

        features = pd.concat([features, ipv4_df], axis=1)
    else:
        ip_geo_cols = ['num_ipv4', 'num_ipv6'] + [f'ipv4_bit_{i}' for i in range(32)]
        for col in ip_geo_cols:
             if col.startswith('ipv4_bit_'): features[col] = np.nan
             else: features[col] = 0

    # DNS Features
    if 'dns' in df.columns:
        features['ttl'] = df_safe['dns'].apply(lambda x: safe_get(x, 'ttl', 0))
        features['has_mx'] = df_safe['dns'].apply(lambda x: 1 if safe_get(x, 'mx_records', []) else 0)
        features['num_ns'] = df_safe['dns'].apply(lambda x: len(safe_get(x, 'ns_records', [])))
        features['fluxiness_score'] = pd.to_numeric(df_safe['dns'].apply(lambda x: safe_get(x, 'dns_fluxiness_score', 0)), errors='coerce')
    else:
        dns_cols = ['ttl', 'has_mx', 'num_ns', 'fluxiness_score']
        for col in dns_cols:
            if col == 'has_mx': features[col] = 0
            elif col == 'num_ns': features[col] = 0
            else: features[col] = np.nan

    # Content Features
    if 'content' in df.columns and 'text' in df.columns:
        features['num_links'] = pd.to_numeric(df_safe['content'].apply(lambda x: safe_get(x, 'num_links')), errors='coerce')
        features['num_scripts'] = pd.to_numeric(df_safe['content'].apply(lambda x: safe_get(x, 'num_scripts')), errors='coerce')
        features['num_iframes'] = pd.to_numeric(df_safe['content'].apply(lambda x: safe_get(x, 'num_iframes')), errors='coerce')
        features['has_meta_refresh'] = df_safe['content'].apply(lambda x: 1 if safe_get(x, 'has_meta_refresh', False) else 0)
    else:
        content_cols = ['num_links', 'num_scripts', 'num_iframes', 'has_meta_refresh']
        for col in content_cols:
             if col == 'has_meta_refresh': features[col] = 0
             else: features[col] = np.nan

    return features

def load_data(folder_path):
    data_list = []
    for subfolder in os.listdir(folder_path):
        json_filename = subfolder + ".json"
        file_path = os.path.join(folder_path, subfolder, json_filename)

        if os.path.isfile(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8-sig') as f:
                    content = json.load(f)
                    if isinstance(content, dict):
                        data_list.append(content)
            except Exception as e:
                print(f"Lỗi khi đọc {file_path}: {e}")

    return pd.DataFrame(data_list)
# Load Data
df_black = load_data(PATH_BLACK)
print(f"black domain: {len(df_black)}")
df_clean_multi = load_data(PATH_CLEAN_MULTI)
print(f"clean multi domain: {len(df_clean_multi)}")
df_clean_vn = load_data(PATH_CLEAN_VN)
print(f"clean VN domain: {len(df_clean_vn)}")

df_black['is_black'] = 1
df_black['source'] = 'black'
df_clean_multi['is_black'] = 0
df_clean_multi['source'] = 'multi'
df_clean_vn['is_black'] = 0
df_clean_vn['source'] = 'vn'

dfs_to_process = [df for df in [df_black, df_clean_multi, df_clean_vn] if not df.empty]
features_list = [extract_features(df.copy()) for df in dfs_to_process] # Dùng copy

# Concat lại
processed_dfs = []
original_dfs = [df for df in [df_black, df_clean_multi, df_clean_vn] if not df.empty]

if len(features_list) == len(original_dfs):
    for features_df, original_df in zip(features_list, original_dfs):
        if not features_df.empty:
            features_df['is_black'] = original_df['is_black']
            features_df['source'] = original_df['source']
            processed_dfs.append(features_df)
        else:
             print(f"Lỗi duplicate")
else:
     exit()


# Chia Data
def split_dataframe(df, random_state):
    if df.empty: return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if 'is_black' not in df.columns:
         return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    if df['is_black'].nunique() < 2:
        train_df, val_test_df = train_test_split(df, test_size=0.3, random_state=random_state)
        if val_test_df.empty:
             return train_df, pd.DataFrame(), pd.DataFrame()
        val_df, test_df = train_test_split(val_test_df, test_size=0.5, random_state=random_state)
        return train_df, val_df, test_df
    else:
        # Cố gắng stratify
        try:
            train_df, val_test_df = train_test_split(
                df, test_size=0.3, random_state=random_state, stratify=df['is_black']
            )
            if val_test_df['is_black'].nunique() < 2:
                val_df, test_df = train_test_split(val_test_df, test_size=0.5, random_state=random_state)
            else:
                 val_df, test_df = train_test_split(
                     val_test_df, test_size=0.5, random_state=random_state, stratify=val_test_df['is_black']
                 )
            return train_df, val_df, test_df
        except ValueError as e_stratify:
             train_df, val_test_df = train_test_split(df, test_size=0.3, random_state=random_state)
             if val_test_df.empty: return train_df, pd.DataFrame(), pd.DataFrame()
             val_df, test_df = train_test_split(val_test_df, test_size=0.5, random_state=random_state)
             return train_df, val_df, test_df

train_list, val_list, test_list = [], [], []
for df in processed_dfs:
    train_df, val_df, test_df = split_dataframe(df, RANDOM_STATE)
    if not train_df.empty: train_list.append(train_df)
    if not val_df.empty: val_list.append(val_df)
    if not test_df.empty: test_list.append(test_df)

df_train = pd.concat(train_list, ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
df_val = pd.concat(val_list, ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)
df_test = pd.concat(test_list, ignore_index=True).sample(frac=1, random_state=RANDOM_STATE)

print(f"Train: {df_train.shape}")
print(f"Val: {df_val.shape}")
print(f"Test: {df_test.shape}")

# domain: length, num_subdomains, num_dashes, entropy, num_black_words_in_domain, is_country_tld, is_common_tld
# Header: has_security, server, is_error_header, transfer_encoding, has_cookie, has_cache_control
# IP: num_ipv4, num_ipv6, org, country, 32 ip
# DNS: ttl, fluxiness_score, has_mx, num_ns
# content: num_links, num_scripts, num_iframes

numeric_features_base = [
    'length',
    'num_subdomains',
    'num_dashes',
    'entropy',
    'num_ipv4',
    'num_ipv6',
    'ttl',
    'num_ns',
    'fluxiness_score',
    'num_links',
    'num_scripts',
    'num_iframes',
    'num_black_words_in_domain'
]
binary_features_base = [
    'is_country_tld',
    'is_common_tld',
    'has_security',
    'is_error_header',
    'has_cookie',
    'has_cache_control',
    'has_mx',
    'has_meta_refresh'
]
ipv4_binary_feature_names = [
    f'ipv4_bit_{i}' for i in range(32)
]

all_numeric_features = numeric_features_base + ipv4_binary_feature_names
all_binary_features = binary_features_base

numeric_features = [col for col in all_numeric_features if col in df_train.columns]
binary_features = [col for col in all_binary_features if col in df_train.columns]

defined_features = set(all_numeric_features + all_binary_features)
actual_features_in_code = set(numeric_features + binary_features)
missing_features = defined_features - actual_features_in_code

cols_in_df = set(df_train.columns) - {'is_black', 'source'}
unassigned_features = cols_in_df - actual_features_in_code

print(f"\nThống kê số features")
print(f"Numeric ({len(numeric_features)}):")
for f in numeric_features:
    print(f"  - {f}")
print(f"\nBinary ({len(binary_features)}):")
for f in binary_features:
    print(f"  - {f}")


feature_columns_to_use = numeric_features + binary_features
X_train = df_train[feature_columns_to_use]
y_train = df_train['is_black']
X_val = df_val[feature_columns_to_use]
y_val = df_val['is_black']
X_test = df_test[feature_columns_to_use]
y_test = df_test['is_black']

# Pipeline tiền xử lý
# Chiến lược Imputation:
# - Numeric: mean (bao gồm cả cột ipv4_bit_* vì chúng là số 0/1/NaN)
# - Categorical: 'Missing' string
# - Binary: 0 (giả định thiếu là không có đặc trưng đó)

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

binary_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value=0)) # Điền 0 cho giá trị thiếu của cột binary
])

# Tạo ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('bin', binary_transformer, binary_features)
    ],
    remainder='drop'
)

# Tiền xử lý
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

processed_feature_names_potential_duplicates = list(preprocessor.get_feature_names_out())
counts = {}
processed_feature_names_temp_unique = []
for item in processed_feature_names_potential_duplicates:
    counts[item] = counts.get(item, 0) + 1
    if counts[item] > 1:
        unique_name = f"{item}_{counts[item]-1}"
        while unique_name in counts:
             counts[item] += 1
             unique_name = f"{item}_{counts[item]-1}"
        processed_feature_names_temp_unique.append(unique_name)
        counts[unique_name] = 1
        print(f"  -> Renamed duplicate '{item}' to '{unique_name}'")
    else:
        processed_feature_names_temp_unique.append(item)

processed_feature_names_xgb_safe = []
invalid_chars_found = False
for name in processed_feature_names_temp_unique:
    original_name = name
    name = name.replace('[', '_sqbo_')
    name = name.replace(']', '_sqbc_')
    name = name.replace('<', '_lt_')
    if name != original_name:
        invalid_chars_found = True
    processed_feature_names_xgb_safe.append(name)

processed_feature_names = processed_feature_names_xgb_safe

X_train_processed_df = pd.DataFrame(X_train_processed, columns=processed_feature_names, index=X_train.index)
X_val_processed_df = pd.DataFrame(X_val_processed, columns=processed_feature_names, index=X_val.index)
X_test_processed_df = pd.DataFrame(X_test_processed, columns=processed_feature_names, index=X_test.index)

print("Shape X_train_processed:", X_train_processed.shape)
print("Shape X_val_processed:", X_val_processed.shape)
print("Shape X_test_processed:", X_test_processed.shape)

print("Tổng số feature sau xử lý:", len(processed_feature_names))

# Train Model XGBoost
print("XGBoost")
model = xgb.XGBClassifier(
    objective='binary:logistic',
    eval_metric='logloss',
    early_stopping_rounds=10,
    random_state=RANDOM_STATE
)
model.fit(
    X_train_processed_df, y_train,
    eval_set=[(X_val_processed_df, y_val)],
    verbose=0
)
y_pred_test = model.predict(X_test_processed_df)
y_proba_test = model.predict_proba(X_test_processed_df)[:, 1]

model.save_model("xgboost_model.json")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_test, target_names=['Clean', 'Black'], digits=4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_test))

# Train Model LightGBM
print("LightGBM")
import lightgbm as lgb
from lightgbm import early_stopping

def clean_and_make_unique(df):
    df.columns = df.columns.str.replace(r'\W', '_', regex=True)

    from collections import defaultdict
    counts = defaultdict(int)
    new_columns = []
    for col in df.columns:
        new_col = col
        while new_col in counts:
            counts[col] += 1
            new_col = f"{col}_{counts[col]}"
        counts[new_col] += 1
        new_columns.append(new_col)

    df.columns = new_columns
    return df

X_train_processed_df = clean_and_make_unique(X_train_processed_df)
X_val_processed_df = clean_and_make_unique(X_val_processed_df)
X_test_processed_df = clean_and_make_unique(X_test_processed_df)

lgbm_model = lgb.LGBMClassifier(
    objective='binary',
    metric='binary_logloss',
    n_estimators=1000,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=0
)

callbacks = [early_stopping(stopping_rounds=50, verbose=True)]

lgbm_model.fit(
    X_train_processed_df, y_train,
    eval_set=[(X_val_processed_df, y_val)],
    eval_metric='logloss',
    callbacks=callbacks
)

lgbm_model.booster_.save_model("lightgbm_model.txt")

y_pred_test_lgbm = lgbm_model.predict(X_test_processed_df)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_test_lgbm, target_names=['Clean', 'Black'], digits=4))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_test_lgbm))

