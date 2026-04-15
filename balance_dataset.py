from datasets import Dataset, concatenate_datasets


# input_dir_test = "anomaly_truly_balanced-test.arrow"
# input_dir_train = "anomaly_truly_balanced-train.arrow"
# ds_1 = Dataset.from_file(input_dir_test)
# ds_2 = Dataset.from_file(input_dir_train)

# ds_1_subset = ds_1.select(range(99))
# ds_2_subset = ds_2.select(range(101))

# ds_combined = concatenate_datasets([ds_1_subset, ds_2_subset])
# ds_combined = ds_combined.shuffle(seed=42)
# output_path = "anomaly_truly_balanced-combined.arrow"
# ds_combined.save_to_disk(output_path)


input_dir = "balanced.arrow"
ds = Dataset.from_file(input_dir)
true = 0
false = 0
for item in ds:
    label = item["classification"]

    if label == 1:
        true = true+1
    elif label == 0: 
        false = false + 1

    print(label)
print(f"True:{true}, False: {false}")