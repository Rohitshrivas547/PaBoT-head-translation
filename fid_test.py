from torch_fidelity import calculate_metrics

def main():
    metrics = calculate_metrics(
        input1='./results/head_exp/test_latest/images/fake_B',
        input2='./datasets/Head/testB',
        fid=True,
        cuda=False
    )

    print("\n===== FID RESULT =====")
    print(metrics)

if __name__ == "__main__":
    main()