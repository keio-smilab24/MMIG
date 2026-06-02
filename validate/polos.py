from .metrics import *


class Polos:
    def collect_coef(self, memory, dataset_name, method, coef_tensor):
        memory.setdefault(dataset_name, {})
        coef = {
            k: round(float(v.numpy() if not isinstance(v, float) else v), 4)
            for k, v in coef_tensor.items()
        }
        memory[dataset_name].update({method: coef})
        gprint(f"[{dataset_name}]", method, coef)

    def compute_score(self, polos_res_file):
        dataset_name = "test"
        path = polos_res_file
        print(f"Processing {dataset_name} ... (path: {path})")
        test_dataset = get_dataset(path)

        mean, _ = compute_polos_score(test_dataset, dataset_name, kendall_type="c")
        return mean

    def compute_score_direct(self, data_result):
        dataset_name = "test"
        test_dataset = get_dataset_from_data(data_result)
        mean, all_scores = compute_polos_score(
            test_dataset, dataset_name, kendall_type="c"
        )
        return mean, all_scores
