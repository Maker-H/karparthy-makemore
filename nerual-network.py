# create the training set of bigram

xs, ys = [], []

words = open('names.txt', 'r').read().splitlines()

chars = sorted(list(set(''.join(words))))
ctoi = {s:i+1 for i,s in enumerate(chars)}
ctoi['.'] = 0

for w in words[:1]:
    print('bigram', w)
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        idx1 = ctoi[ch1]
        idx2 = ctoi[ch2]
        print(ch1, ch2, ':', idx1, idx2)
        xs.append(idx1)
        ys.append(idx2)

import torch
xs = torch.Tensor(xs)
ys = torch.Tensor(ys)