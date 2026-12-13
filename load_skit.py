from datasets import load_dataset

dataset = load_dataset("skit-ai/skit-s2i")
train_data = dataset["train"]
test_data = dataset["test"]

sample = train_data[0]
audio_array = sample["audio"]["array"]
sr = sample["audio"]["sampling_rate"]
label = sample["intent_class"]
text_template = sample["template"]

print("Sample rate:", sr)
print("Intent class:", label)
print("Template:", text_template)
print("Audio shape:", audio_array.shape)
