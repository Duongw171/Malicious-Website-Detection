import sys
import os
from Predictor import predict
import time

if __name__ == "__main__":
    domains = []
    if len(sys.argv) > 1:
        domain_file = sys.argv[1]
        if os.path.isfile(domain_file):
            with open(domain_file, 'r', encoding='utf-8') as f:
                domains = [line.strip() for line in f if line.strip()]
        else:
            print(f"File domain không tồn tại: {domain_file}")
            sys.exit(1)
    else:
        print("Chưa truyền file domain, vui lòng cung cấp file danh sách domain.")
        sys.exit(1)

    t1 = time.time()
    predict(domains)
    t2 = time.time()
    print(f"Tgian tổng {len(domains)} domains: {t2 - t1} s")
