from genomic_benchmarks.dataset_getters.pytorch_datasets import HumanNontataPromoters

train = HumanNontataPromoters(split="train", version=0)
test = HumanNontataPromoters(split="test", version=0)

seq, label = train[0]
print(len(train), len(test))
print(seq[:60], label)