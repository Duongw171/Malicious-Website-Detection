import pandas as pd
from Config_Loader import load_config
import os
import torch
from Quadrakill_Processor import processor
from Model.QuadraKill import QuadraKill
import torch.optim as optim
import xgboost as xgb
import time

def check_domain_in_training_sets(domain):
    base_path = r"D:\PythonProject\SCS\Training\Emb"
    domain_folder_black = os.path.join(base_path, "black", domain)
    domain_folder_vn = os.path.join(base_path, "clean", "vn", domain)
    domain_folder_multi = os.path.join(base_path, "clean", "multi", domain)

    if os.path.isdir(domain_folder_black):
        print(f"\t---Píp píp píp {domain:<30} đã có: BLACK")
        return True
    if os.path.isdir(domain_folder_vn):
        print(f"\t---Píp píp píp {domain:<30} đã có: CLEAN/VN")
        return True
    if os.path.isdir(domain_folder_multi):
        print(f"\t---Píp píp píp {domain:<30} đã có: CLEAN/MULTI")
        return True
    return False

# def predict(domains):
#     config = load_config()
#
#     processed_results, error_results = processor(domains, config)
#
#     model_repo = config["model_repo"]
#     model_path = os.path.join(model_repo, config["quadrakill"])
#
#     checkpoint = torch.load(model_path, map_location= "cpu")
#
#     model = QuadraKill(1536, 53)
#     model.load_state_dict(checkpoint['model_state_dict'])
#
#     optimizer = optim.Adam(model.parameters())
#     optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#     model.eval()
#
#     for domain, data in processed_results.items():
#         # if not check_domain_in_training_sets(domain):
#         try:
#             domain_emb = data['domain_emb']
#             headers_emb = data['headers_emb']
#             content_emb = data['content_emb']
#             normal_feat = data['features']
#
#             with torch.no_grad():
#                 outputs = model(domain_emb, headers_emb, content_emb, normal_feat)
#                 softmax_output = torch.nn.functional.softmax(outputs, dim=1)
#                 predicted_class = torch.argmax(softmax_output, dim=1)
#                 predicted_prob = softmax_output[0][predicted_class].item()
#                 label = 'black' if predicted_class.item() == 1 else 'clean'
#
#                 print(f"\t\nKết quả {label:<6}: {domain:<30} xác suất: {predicted_prob * 100:.2f}%")
#                 check_domain_in_training_sets(domain)
#
#         except Exception as e:
#             print(f"Lỗi khi xử lý domain {domain}: {e}")
#
#     if error_results:
#         xgb_path = os.path.join(model_repo, config.get("xg_base"))
#         xgb_model = xgb.XGBClassifier()
#         xgb_model.load_model(xgb_path)
#
#         for domain, data in error_results.items():
#             if xgb_model is None:
#                 print(f"- {domain}: Bỏ qua do không có model XGBoost.")
#                 continue
#
#             try:
#                 features_np = data["features"]
#                 if isinstance(features_np, pd.DataFrame):
#                     features_np = features_np.values
#                 elif isinstance(features_np, torch.Tensor):
#                     features_np = features_np.numpy()
#                 elif not hasattr(features_np, "shape"):
#                     raise ValueError("Feature format không hợp lệ")
#
#                 preds = xgb_model.predict(features_np)
#                 probs = xgb_model.predict_proba(features_np)
#
#                 label = 'black' if preds[0] == 1 else 'clean'
#                 prob = probs[0][preds[0]]
#
#                 print(f"- {domain}: XGBoost dự đoán {label} với xác suất {prob * 100:.2f}%")
#
#             except Exception as e:
#                 print(f"- {domain}: Lỗi khi dự đoán XGBoost: {e}")

def predict(domains):
    config = load_config()

    chunk_size = config["batch_size"]
    domain_chunks = [domains[i:i + chunk_size] for i in range(0, len(domains), chunk_size)]

    model_repo = config["model_repo"]
    model_path = os.path.join(model_repo, config["quadrakill"])

    checkpoint = torch.load(model_path, map_location="cpu")

    model = QuadraKill(1536, 53)
    model.load_state_dict(checkpoint['model_state_dict'])

    optimizer = optim.Adam(model.parameters())
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    model.eval()

    for idx, chunk in enumerate(domain_chunks, 1):
        print(f"Xử lý chunk {idx} với {len(chunk)} domains")

        processed_results, error_results = processor(chunk, config)

        for domain, data in processed_results.items():
            try:
                domain_emb = data['domain_emb']
                headers_emb = data['headers_emb']
                content_emb = data['content_emb']
                normal_feat = data['features']

                with torch.no_grad():
                    outputs = model(domain_emb, headers_emb, content_emb, normal_feat)
                    softmax_output = torch.nn.functional.softmax(outputs, dim=1)
                    predicted_class = torch.argmax(softmax_output, dim=1)
                    predicted_prob = softmax_output[0][predicted_class].item()
                    label = 'black' if predicted_class.item() == 1 else 'clean'

                    print(f"\t\nKết quả {label:<6}: {domain:<30} xác suất: {predicted_prob * 100:.2f}%")

            except Exception as e:
                print(f"Lỗi khi xử lý domain {domain}: {e}")

        # Xử lý error_results tương tự (hoặc theo logic bạn muốn)
        if error_results:
            xgb_path = os.path.join(model_repo, config.get("xg_base"))
            xgb_model = xgb.XGBClassifier()
            xgb_model.load_model(xgb_path)

            for domain, data in error_results.items():
                try:
                    features_np = data["features"]
                    if isinstance(features_np, pd.DataFrame):
                        features_np = features_np.values
                    elif isinstance(features_np, torch.Tensor):
                        features_np = features_np.numpy()
                    elif not hasattr(features_np, "shape"):
                        raise ValueError("Feature format không hợp lệ")

                    preds = xgb_model.predict(features_np)
                    probs = xgb_model.predict_proba(features_np)

                    label = 'black' if preds[0] == 1 else 'clean'
                    prob = probs[0][preds[0]]

                    print(f"- {domain}: XGBoost dự đoán {label} với xác suất {prob * 100:.2f}%")

                except Exception as e:
                    print(f"- {domain}: Lỗi khi dự đoán XGBoost: {e}")