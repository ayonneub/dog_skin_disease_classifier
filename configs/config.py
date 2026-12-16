import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = os.path.join(
    os.path.dirname(PROJECT_ROOT), "datasets", "dog_skin_disease"
)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
class TrainConfig(object):
    def __init__(self):
        #model
        self.model_name= "efficientnet_b2"
        self.pretrained= True
        self.dropout= 0.3
        # Data
        self.data_dir = DATASET_ROOT
        self.output_dir = os.path.join(OUTPUT_DIR,self.model_name)
        self.num_classes = 4
        self.class_names = [
            "bacterial_dermatosis",
            "fungal_infection",
            "healthy",
            "hypersensitivity_dermatitis",
        ]
        self.image_size = 224           # input resolution for the model
        self.resize_size = 256          # resize before center-crop
        # Training
        self.batch_size = 32
        self.num_workers = 4
        self.pin_memory = True
        # Phase 1: classifier head only
        self.phase1_epochs = 10
        self.phase1_lr = 1e-3
        # Phase 2: full fine-tuning
        self.phase2_epochs = 100
        self.phase2_lr = 1e-4
        self.weight_decay = 1e-4
        # Early stopping applied to phase 2
        self.patience = 20
        self.min_delta = 1e-4
        # Scheduler
        self.scheduler = "cosine"       
        self.class_weight_strategy = "balanced"
        # Reproducibility
        self.seed = 42
        # Device
        self.device = "cuda"            
        # Logging
        self.log_interval = 20          
        self.save_best_only = True
