from transformers import AutoConfig, AutoModelForTokenClassification
from labels import LABEL2ID, ID2LABEL

def create_model(model_name: str):
    config = AutoConfig.from_pretrained(
        model_name,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        # problem_type="token_classification"
    )

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True  # IMPORTANT
    )
    return model