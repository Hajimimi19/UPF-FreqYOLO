from ultralytics import YOLO
import os 


if __name__ == '__main__':

    path = r"ultralytics-main\ultralytics\cfg\models\12\yolo12_MPFormer_EDGE_FFT1.yaml"
    model = YOLO(path)

    # Train the model on the COCO8 dataset for 100 epochs
    train_results = model.train(
        data=r"ultralytics-main\data2\data.yaml",  # Path to dataset configuration file
        batch=2,  # Batch size for training
        epochs=100,  # Number of training epochs
        imgsz=640,  # Image size for training
        device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
        workers=0,  # Number of worker threads for data loading
        save=True,  # 明确指定保存模型
        patience=100,  # Early stopping patience
        amp=False,
        project="yolo12_MPFormer_EDGE_FFT",  # Directory to save training results
    )

    path = r"ultralytics-main\ultralytics\cfg\models\11\yolo11.yaml"
    model = YOLO(path)

    # Train the model on the COCO8 dataset for 100 epochs
    train_results = model.train(
        data=r"ultralytics-main\data3\data.yaml",  # Path to dataset configuration file
        batch=2,  # Batch size for training
        epochs=100,  # Number of training epochs
        imgsz=640,  # Image size for training
        device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
        workers=0,  # Number of worker threads for data loading
        save=True,  # 明确指定保存模型
        patience=100,  # Early stopping patience
        amp=False,
        project="yolo11",  # Directory to save training results
    )

    path = r"ultralytics-main\ultralytics\cfg\models\12\yolo12.yaml"
    model = YOLO(path)

    # Train the model on the COCO8 dataset for 100 epochs
    train_results = model.train(
        data=r"ultralytics-main\data3\data.yaml",  # Path to dataset configuration file
        batch=2,  # Batch size for training
        epochs=100,  # Number of training epochs
        imgsz=640,  # Image size for training
        device="0",  # Device to run on (e.g., 'cpu', 0, [0,1,2,3])
        workers=0,  # Number of worker threads for data loading
        save=True,  # 明确指定保存模型
        patience=100,  # Early stopping patience
        amp=False,
        project="yolo12",  # Directory to save training results
    )

    
    