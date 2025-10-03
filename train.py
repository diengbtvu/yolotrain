"""
Training YOLO Classification Model
Y hệt file Colab - Chạy trên local
CHỐNG OVERFITTING MẠNH
"""

import os
import random
import shutil
from pathlib import Path
import splitfolders
import torch
import numpy as np
from ultralytics import YOLO
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Try import rich
try:
    from rich import print as rprint
except ImportError:
    print("[WARNING] 'rich' not installed. Using standard print.")
    print("For colorful output: pip install rich")
    rprint = print

# Import từ config
from config import DATASET_DIR, RESULTS_DIR, RANDOM_SEED

# ===== PATHS =====
DATA_DIR = DATASET_DIR  # Local dataset path
OUT_DIR = 'yolo_face_cls_data_v2'
RESEARCH_DIR = 'research_results'  # Thư mục lưu kết quả research

# ===== THAM SỐ TRAINING - CHỐNG OVERFITTING MẠNH =====
# Train tất cả các version và size
YOLO_VERSIONS = ['v8', 'v11', 'v12']
MODEL_SIZES = ['n', 's', 'm', 'l']

EPOCHS = 300
IMGSZ = 160
BATCH = 32          # Giảm batch size
PATIENCE = 50       # Tăng patience
LR0 = 1e-4          # Learning rate rất nhỏ
MIN_LR = 1e-6       # Minimum learning rate
DROPOUT = 0.5       # Dropout cao
WEIGHT_DECAY = 1e-3 # Weight decay cao
SEED = RANDOM_SEED

# Set seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

os.environ['YOLO_VERBOSE'] = 'False'
os.environ['WANDB_DISABLED'] = 'true'

# ===== MAIN EXECUTION =====

rprint('[bold red]TRAINING TẤT CẢ CÁC MÔ HÌNH YOLO - CHỐNG OVERFITTING MẠNH[/bold red]')

# Tạo thư mục research với timestamp
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
session_dir = os.path.join(RESEARCH_DIR, f"training_session_{timestamp}")
os.makedirs(session_dir, exist_ok=True)

# Tạo các thư mục con
plots_dir = os.path.join(session_dir, "plots")
metrics_dir = os.path.join(session_dir, "metrics")
models_dir = os.path.join(session_dir, "models")
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(metrics_dir, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

rprint(f'[green]Kết quả sẽ được lưu vào: {session_dir}[/green]')

# ===== TỰ ĐỘNG TẢI TẤT CẢ CÁC MODEL WEIGHTS =====
rprint('\n[bold yellow]Kiểm tra và tải model weights...[/bold yellow]')

all_model_weights = []
for version in YOLO_VERSIONS:
    for size in MODEL_SIZES:
        if version == 'v12':
            weight_name = f'yolo12{size}-cls.pt'
        elif version == 'v11':
            weight_name = f'yolo11{size}-cls.pt'
        else:
            weight_name = f'yolov8{size}-cls.pt'
        all_model_weights.append((version, size, weight_name))

# Tải tất cả model weights
for version, size, weight_name in all_model_weights:
    rprint(f'[cyan]Đang kiểm tra model: {weight_name}...[/cyan]')
    try:
        # YOLO sẽ tự động tải model nếu chưa có
        temp_model = YOLO(weight_name)
        rprint(f'[green]✓ Model {weight_name} đã sẵn sàng[/green]')
        del temp_model  # Giải phóng bộ nhớ
    except Exception as e:
        rprint(f'[red]✗ Lỗi khi tải {weight_name}: {str(e)}[/red]')

rprint('[bold green]✓ Tất cả model weights đã sẵn sàng![/bold green]\n')

# Tái tạo dataset với tỉ lệ khác (chỉ làm 1 lần)
if os.path.exists(OUT_DIR):
    shutil.rmtree(OUT_DIR)

rprint('[bold cyan]Tạo lại dataset với tỉ lệ 60/20/20...[/bold cyan]')
splitfolders.ratio(
    DATA_DIR,
    output=OUT_DIR,
    seed=SEED,
    ratio=(0.6, 0.2, 0.2),  # Train/Val/Test
    group_prefix=None,
    move=False,
)

# Thống kê dataset
for split in ['train', 'val', 'test']:
    split_dir = os.path.join(OUT_DIR, split)
    if os.path.exists(split_dir):
        classes = [p for p in os.listdir(split_dir) if os.path.isdir(os.path.join(split_dir, p))]
        total_imgs = sum(len(os.listdir(os.path.join(split_dir, cls))) for cls in classes)
        rprint(f'{split.upper()}: {len(classes)} lớp, {total_imgs:,} ảnh')

# Dictionary để lưu kết quả tất cả models
all_results = {}

# Loop qua tất cả versions và sizes
for YOLO_VERSION in YOLO_VERSIONS:
    for MODEL_SIZE in MODEL_SIZES:
        model_name = f"{YOLO_VERSION}_{MODEL_SIZE}"
        
        # Auto-select model weights
        if YOLO_VERSION == 'v12':
            MODEL_WEIGHTS = f'yolo12{MODEL_SIZE}-cls.pt'
        elif YOLO_VERSION == 'v11':
            MODEL_WEIGHTS = f'yolo11{MODEL_SIZE}-cls.pt'
        else:
            MODEL_WEIGHTS = f'yolov8{MODEL_SIZE}-cls.pt'
        
        rprint(f'\n{"="*80}')
        rprint(f'[bold magenta]BẮT ĐẦU TRAINING: {model_name.upper()}[/bold magenta]')
        rprint(f'{"="*80}')
        
        # Khởi tạo model
        model = YOLO(MODEL_WEIGHTS)
        
        rprint('[bold yellow]CẤU HÌNH TRAINING:[/bold yellow]')
        rprint(f'- Model: {MODEL_WEIGHTS}')
        rprint(f'- Learning rate: {LR0} (rất thấp)')
        rprint(f'- Dropout: {DROPOUT} (cao)')
        rprint(f'- Weight decay: {WEIGHT_DECAY} (cao)')
        rprint(f'- Batch size: {BATCH} (nhỏ)')
        rprint(f'- Data split: 60/20/20')
        rprint(f'- Patience: {PATIENCE} epochs')
        
        try:
            results = model.train(
                data=OUT_DIR,
                epochs=EPOCHS,
                imgsz=IMGSZ,
                batch=BATCH,
                patience=PATIENCE,

                # Learning rate settings (QUAN TRỌNG)
                lr0=LR0,                    # Learning rate thấp
                lrf=0.01,                   # Final LR = lr0 * lrf
                momentum=0.937,
                weight_decay=WEIGHT_DECAY,   # Regularization mạnh
                dropout=DROPOUT,             # Dropout cao

                # Data augmentation MẠNH HƠN
                degrees=20.0,        # Xoay ±20 độ
                translate=0.2,       # Dịch chuyển 20%
                scale=0.8,           # Scale ±80%
                shear=10.0,          # Shear ±10 độ
                perspective=0.0005,  # Perspective transform
                fliplr=0.5,          # Flip ngang 50%
                flipud=0.1,          # Flip dọc 10%
                mosaic=0.0,          # Không dùng mosaic
                mixup=0.3,           # Mixup cao 30%
                copy_paste=0.0,      # Không copy-paste
                erasing=0.5,         # Random erasing 50%
                crop_fraction=1.0,

                # Regularization thêm
                hsv_h=0.02,          # Hue variation
                hsv_s=0.8,           # Saturation
                hsv_v=0.5,           # Value/brightness

                # Optimizer
                optimizer='AdamW',    # AdamW cho regularization tốt
                cos_lr=True,         # Cosine learning rate decay

                # Training settings
                project="face_anti_overfitting",
                name=f'face_cls_{model_name}',
                seed=SEED,
                pretrained=True,
                plots=True,
                save=True,
                save_period=20,      # Lưu mỗi 20 epochs

                # Validation
                val=True,
                fraction=1.0,

                # Performance
                device=0 if torch.cuda.is_available() else 'cpu',
                workers=0,           # 0 cho Windows (4 cho Linux)
                verbose=True,

                # Early stopping dựa trên validation loss thay vì accuracy
                # (YOLO tự động dùng validation loss cho early stopping)
            )

            # Tìm model tốt nhất
            project_dir = Path("face_anti_overfitting")
            run_dir = project_dir / f'face_cls_{model_name}'
            best_weights = run_dir / 'weights' / 'best.pt'

            if best_weights.exists():
                rprint(f'[bold green]✓ Training {model_name} hoàn thành![/bold green]')
                rprint(f'[green]Model weights: {best_weights}[/green]')

                # Test model
                test_model = YOLO(str(best_weights))

                # Evaluate trên test set
                rprint('[bold cyan]Đánh giá trên test set...[/bold cyan]')
                test_results = test_model.val(data=f"{OUT_DIR}/test", split='test')

                rprint('[bold magenta]KẾT QUẢ:[/bold magenta]')
                rprint(f'  - Test Top-1 Accuracy: {test_results.top1:.4f}')
                rprint(f'  - Test Top-5 Accuracy: {test_results.top5:.4f}')

                # Kiểm tra overfitting
                train_results = test_model.val(data=f"{OUT_DIR}/train", split='train')
                val_results = test_model.val(data=f"{OUT_DIR}/val", split='val')

                train_acc = train_results.top1
                val_acc = val_results.top1
                test_acc = test_results.top1

                rprint('[bold yellow]KIỂM TRA OVERFITTING:[/bold yellow]')
                rprint(f'  - Train Accuracy: {train_acc:.4f}')
                rprint(f'  - Val Accuracy: {val_acc:.4f}')
                rprint(f'  - Test Accuracy: {test_acc:.4f}')

                gap_train_val = train_acc - val_acc
                gap_train_test = train_acc - test_acc

                rprint(f'  - Train-Val Gap: {gap_train_val:.4f}')
                rprint(f'  - Train-Test Gap: {gap_train_test:.4f}')

                if gap_train_val > 0.1 or gap_train_test > 0.1:
                    rprint('[red]⚠️  Vẫn có dấu hiệu overfitting![/red]')
                    overfitting_status = 'Overfitting'
                else:
                    rprint('[green]✓ Model có vẻ tổng quát tốt![/green]')
                    overfitting_status = 'Good'
                
                # Lưu kết quả
                all_results[model_name] = {
                    'model_name': model_name,
                    'yolo_version': YOLO_VERSION,
                    'model_size': MODEL_SIZE,
                    'train_acc': float(train_acc),
                    'val_acc': float(val_acc),
                    'test_acc': float(test_acc),
                    'train_top5': float(train_results.top5),
                    'val_top5': float(val_results.top5),
                    'test_top5': float(test_results.top5),
                    'gap_train_val': float(gap_train_val),
                    'gap_train_test': float(gap_train_test),
                    'status': overfitting_status,
                    'weights_path': str(best_weights),
                    'training_time': timestamp
                }
                
                # Lưu metrics từng model vào JSON
                model_metrics_file = os.path.join(metrics_dir, f"{model_name}_metrics.json")
                with open(model_metrics_file, 'w', encoding='utf-8') as f:
                    json.dump(all_results[model_name], f, indent=2, ensure_ascii=False)
                rprint(f'[cyan]Đã lưu metrics: {model_metrics_file}[/cyan]')
                
                # Copy training results (CSV files từ YOLO)
                run_dir_results = run_dir / 'results.csv'
                if run_dir_results.exists():
                    shutil.copy(str(run_dir_results), os.path.join(metrics_dir, f"{model_name}_results.csv"))
                    rprint(f'[cyan]Đã lưu results.csv cho {model_name}[/cyan]')
                
                # Copy plots từ training
                plots_source = run_dir / 'plots'
                if plots_source.exists():
                    model_plots_dir = os.path.join(plots_dir, model_name)
                    if os.path.exists(model_plots_dir):
                        shutil.rmtree(model_plots_dir)
                    shutil.copytree(str(plots_source), model_plots_dir)
                    rprint(f'[cyan]Đã lưu plots cho {model_name}[/cyan]')
                
                # Copy best model to results directory
                final_model_path = os.path.join(RESULTS_DIR, f"yolo{YOLO_VERSION}_{MODEL_SIZE}_best.pt")
                shutil.copy(str(best_weights), final_model_path)
                rprint(f'[bold green]Model đã copy đến: {final_model_path}[/bold green]')
                
                # Copy to research models directory
                research_model_path = os.path.join(models_dir, f"{model_name}_best.pt")
                shutil.copy(str(best_weights), research_model_path)
                rprint(f'[green]Model đã lưu vào research: {research_model_path}[/green]')
                
            else:
                rprint(f'[red]Không tìm thấy weights cho {model_name}![/red]')
                all_results[model_name] = {'status': 'Failed', 'error': 'Weights not found'}

        except KeyboardInterrupt:
            rprint(f'[yellow]Training {model_name} bị dừng bởi người dùng[/yellow]')
            all_results[model_name] = {'status': 'Interrupted'}
            break  # Thoát khỏi vòng lặp
        except Exception as e:
            rprint(f'[red]Lỗi khi train {model_name}: {str(e)}[/red]')
            import traceback
            traceback.print_exc()
            all_results[model_name] = {'status': 'Error', 'error': str(e)}
            continue  # Tiếp tục với model tiếp theo

# ===== PHÂN TÍCH VÀ TẠO BIỂU ĐỒ SO SÁNH =====
rprint(f'\n{"="*80}')
rprint('[bold cyan]PHÂN TÍCH VÀ LƯU KẾT QUẢ[/bold cyan]')
rprint(f'{"="*80}\n')

# Lưu tất cả kết quả vào một file JSON tổng hợp
all_results_file = os.path.join(session_dir, 'all_models_summary.json')
with open(all_results_file, 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2, ensure_ascii=False)
rprint(f'[green]✓ Đã lưu tổng hợp JSON: {all_results_file}[/green]')

if all_results:
    # Tìm model tốt nhất
    best_model = None
    best_test_acc = 0
    
    for model_name, result in all_results.items():
        rprint(f'[bold]{model_name.upper()}[/bold]')
        if 'test_acc' in result:
            rprint(f'  Train Acc: {result["train_acc"]:.4f}')
            rprint(f'  Val Acc:   {result["val_acc"]:.4f}')
            rprint(f'  Test Acc:  {result["test_acc"]:.4f}')
            rprint(f'  Gap (T-V): {result["gap_train_val"]:.4f}')
            rprint(f'  Gap (T-T): {result["gap_train_test"]:.4f}')
            rprint(f'  Status:    {result["status"]}')
            
            if result['test_acc'] > best_test_acc:
                best_test_acc = result['test_acc']
                best_model = model_name
        else:
            rprint(f'  Status: {result["status"]}')
            if 'error' in result:
                rprint(f'  Error: {result["error"]}')
        rprint()
    
    if best_model:
        rprint(f'[bold green]MODEL TỐT NHẤT: {best_model.upper()} với Test Accuracy = {best_test_acc:.4f}[/bold green]')
        
        # Copy best model to api_server
        best_weights_path = all_results[best_model]['weights_path']
        api_server_dir = "api_server"
        os.makedirs(api_server_dir, exist_ok=True)
        api_model_path = os.path.join(api_server_dir, "best.pt")
        shutil.copy(best_weights_path, api_model_path)
        rprint(f'[bold green]Model tốt nhất đã copy đến api_server/best.pt[/bold green]')
    
    # ===== TẠO BẢNG SO SÁNH CSV =====
    rprint('\n[bold cyan]Tạo bảng so sánh CSV...[/bold cyan]')
    comparison_data = []
    for model_name, result in all_results.items():
        if 'test_acc' in result:
            comparison_data.append({
                'Model': model_name,
                'YOLO_Version': result.get('yolo_version', 'N/A'),
                'Model_Size': result.get('model_size', 'N/A'),
                'Train_Acc': result['train_acc'],
                'Val_Acc': result['val_acc'],
                'Test_Acc': result['test_acc'],
                'Train_Top5': result.get('train_top5', 0),
                'Val_Top5': result.get('val_top5', 0),
                'Test_Top5': result.get('test_top5', 0),
                'Gap_Train_Val': result['gap_train_val'],
                'Gap_Train_Test': result['gap_train_test'],
                'Status': result['status']
            })
    
    if comparison_data:
        df_comparison = pd.DataFrame(comparison_data)
        df_comparison = df_comparison.sort_values('Test_Acc', ascending=False)
        
        csv_file = os.path.join(session_dir, 'models_comparison.csv')
        df_comparison.to_csv(csv_file, index=False, encoding='utf-8-sig')
        rprint(f'[green]✓ Đã lưu bảng so sánh: {csv_file}[/green]')
        
        # ===== TẠO BIỂU ĐỒ SO SÁNH =====
        rprint('[bold cyan]Tạo biểu đồ so sánh...[/bold cyan]')
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
        # 1. So sánh Accuracy (Train/Val/Test)
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(df_comparison))
        width = 0.25
        
        ax.bar(x - width, df_comparison['Train_Acc'], width, label='Train Accuracy', alpha=0.8)
        ax.bar(x, df_comparison['Val_Acc'], width, label='Val Accuracy', alpha=0.8)
        ax.bar(x + width, df_comparison['Test_Acc'], width, label='Test Accuracy', alpha=0.8)
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Model Comparison: Train/Val/Test Accuracy', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'comparison_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        rprint('[green]✓ Đã tạo: comparison_accuracy.png[/green]')
        
        # 2. So sánh Overfitting Gap
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(df_comparison))
        width = 0.35
        
        ax.bar(x - width/2, df_comparison['Gap_Train_Val'], width, label='Train-Val Gap', alpha=0.8)
        ax.bar(x + width/2, df_comparison['Gap_Train_Test'], width, label='Train-Test Gap', alpha=0.8)
        ax.axhline(y=0.1, color='r', linestyle='--', label='Overfitting Threshold (0.1)', linewidth=2)
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy Gap', fontsize=12, fontweight='bold')
        ax.set_title('Overfitting Analysis: Train-Val and Train-Test Gaps', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'comparison_overfitting_gap.png'), dpi=300, bbox_inches='tight')
        plt.close()
        rprint('[green]✓ Đã tạo: comparison_overfitting_gap.png[/green]')
        
        # 3. Test Accuracy by Model Size
        fig, ax = plt.subplots(figsize=(10, 8))
        for version in df_comparison['YOLO_Version'].unique():
            version_data = df_comparison[df_comparison['YOLO_Version'] == version]
            ax.plot(version_data['Model_Size'], version_data['Test_Acc'], 
                   marker='o', linewidth=2, markersize=8, label=f'YOLO{version}')
        
        ax.set_xlabel('Model Size', fontsize=12, fontweight='bold')
        ax.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Test Accuracy by Model Size and YOLO Version', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'comparison_size_vs_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        rprint('[green]✓ Đã tạo: comparison_size_vs_accuracy.png[/green]')
        
        # 4. Heatmap of Test Accuracy
        pivot_table = df_comparison.pivot(index='YOLO_Version', columns='Model_Size', values='Test_Acc')
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(pivot_table, annot=True, fmt='.4f', cmap='YlGnBu', 
                   cbar_kws={'label': 'Test Accuracy'}, ax=ax, linewidths=0.5)
        ax.set_title('Test Accuracy Heatmap: YOLO Version vs Model Size', fontsize=14, fontweight='bold')
        ax.set_xlabel('Model Size', fontsize=12, fontweight='bold')
        ax.set_ylabel('YOLO Version', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'comparison_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()
        rprint('[green]✓ Đã tạo: comparison_heatmap.png[/green]')
        
        # 5. Top-5 Accuracy Comparison
        fig, ax = plt.subplots(figsize=(14, 8))
        x = np.arange(len(df_comparison))
        width = 0.25
        
        ax.bar(x - width, df_comparison['Train_Top5'], width, label='Train Top-5', alpha=0.8)
        ax.bar(x, df_comparison['Val_Top5'], width, label='Val Top-5', alpha=0.8)
        ax.bar(x + width, df_comparison['Test_Top5'], width, label='Test Top-5', alpha=0.8)
        
        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Top-5 Accuracy', fontsize=12, fontweight='bold')
        ax.set_title('Model Comparison: Top-5 Accuracy', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(df_comparison['Model'], rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, 'comparison_top5_accuracy.png'), dpi=300, bbox_inches='tight')
        plt.close()
        rprint('[green]✓ Đã tạo: comparison_top5_accuracy.png[/green]')
        
        rprint(f'\n[bold green]✓ Tất cả biểu đồ đã được lưu vào: {plots_dir}[/bold green]')
    
    # ===== LƯU TRAINING CONFIGURATION =====
    config_info = {
        'timestamp': timestamp,
        'session_dir': session_dir,
        'yolo_versions': YOLO_VERSIONS,
        'model_sizes': MODEL_SIZES,
        'epochs': EPOCHS,
        'image_size': IMGSZ,
        'batch_size': BATCH,
        'patience': PATIENCE,
        'learning_rate': LR0,
        'dropout': DROPOUT,
        'weight_decay': WEIGHT_DECAY,
        'seed': SEED,
        'data_split': '60/20/20 (train/val/test)',
        'best_model': best_model if best_model else 'N/A',
        'best_test_accuracy': best_test_acc if best_model else 0
    }
    
    config_file = os.path.join(session_dir, 'training_config.json')
    with open(config_file, 'w', encoding='utf-8') as f:
        json.dump(config_info, f, indent=2, ensure_ascii=False)
    rprint(f'[green] Đã lưu cấu hình training: {config_file}[/green]')
    
    # ===== PRINT SUMMARY =====
    rprint(f'\n{"="*80}')
    rprint('[bold magenta]TỔNG KẾT KẾT QUẢ TẤT CẢ CÁC MODEL[/bold magenta]')
    rprint(f'{"="*80}\n')
    
    for model_name, result in all_results.items():
        rprint(f'[bold]{model_name.upper()}[/bold]')
        if 'test_acc' in result:
            rprint(f'  Train Acc: {result["train_acc"]:.4f}')
            rprint(f'  Val Acc:   {result["val_acc"]:.4f}')
            rprint(f'  Test Acc:  {result["test_acc"]:.4f}')
            rprint(f'  Gap (T-V): {result["gap_train_val"]:.4f}')
            rprint(f'  Gap (T-T): {result["gap_train_test"]:.4f}')
            rprint(f'  Status:    {result["status"]}')
        else:
            rprint(f'  Status: {result["status"]}')
            if 'error' in result:
                rprint(f'  Error: {result["error"]}')
        rprint()
    
    if best_model:
        rprint(f'[bold green] MODEL TỐT NHẤT: {best_model.upper()} với Test Accuracy = {best_test_acc:.4f}[/bold green]')
    
    rprint(f'\n[bold cyan] TẤT CẢ KẾT QUẢ ĐÃ ĐƯỢC LƯU TẠI:[/bold cyan]')
    rprint(f'[cyan]{session_dir}[/cyan]')
    rprint(f'  - Metrics (JSON + CSV): {metrics_dir}')
    rprint(f'  - Plots & Comparisons: {plots_dir}')
    rprint(f'  - Model Weights: {models_dir}')
    
else:
    rprint('[red]Không có model nào được train thành công![/red]')
