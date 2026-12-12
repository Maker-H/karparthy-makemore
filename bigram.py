words = open('names.txt', 'r').read().splitlines()

# print(words[:10])
# print(min(len(w) for w in words))
# print(max(len(w) for w in words))

b = {}
for w in words:
    chs = ['<S>'] + list(w) + ['<E>']
    for ch1, ch2 in zip(chs, chs[1:]):
        bigram = (ch1, ch2)
        b[bigram] = b.get(bigram, 0) + 1

b = sorted(b.items(), key=lambda kv: -kv[1])

import matplotlib.pyplot as plt
import torch 
a = torch.zeros((3, 5), dtype=torch.int32)
a[1, 3] +=1

N = torch.zeros((27, 27), dtype=torch.int32)

chars = sorted(list(set(''.join(words))))
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
# stoi['<E>'] = 27

itos = {i:s for s, i in stoi.items()}

for w in words:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        N[ix1, ix2] +=1


# plt.figure(figsize=(16, 16))
# plt.imshow(N, cmap='Blues')
# for i in range(27):
#     for j in range(27):
#         chstr = itos[i] + itos[j]
#         plt.text(j, i , chstr, ha="center", va="bottom", color='gray')
#         plt.text(j, i, N[i, j].item(), ha="center", va="top", color='gray')
# plt.axis('off')

# plt.show()

prob = N[0].float()
prob = prob / prob.sum()
print('Nprob', prob)
generator = torch.Generator().manual_seed(2147483647)
idx = torch.multinomial(prob, num_samples=1, replacement=True, generator=generator).item()
print('Nidx', idx)

P = (N+1).float()
P = P / P.sum(1, keepdim=True)

log_likelihook = 0.0
n=0
for w in ["andrejq"]:
    chs = ['.'] + list(w) + ['.']
    for ch1, ch2 in zip(chs, chs[1:]):
        ix1 = stoi[ch1]
        ix2 = stoi[ch2]
        prob = P[ix1, ix2]
        logprob = torch.log(prob)
        log_likelihook += logprob
        n+=1
        print(f'{ch1}{ch2}: {prob:.4f} {logprob:.4f}')
print(f'{log_likelihook=}')
nll = -log_likelihook
print(f'{nll}')
print(f'{nll/n}')


# generator = torch.Generator().manual_seed(2147483647)

# for i in range(50):
#     idx = 0
#     out = list()
#     while True:
#         prob = N[idx].float()
#         prob = prob / prob.sum()
#         idx = torch.multinomial(prob, num_samples=1, replacement=True, generator=generator).item()
#         out.append(itos[idx])
#         if idx == 0: #end token
#             break
#     print(''.join(out))

# generator = torch.Generator().manual_seed(2147483647)
# prob = torch.rand(3, generator=generator)
# prob = prob/prob.sum()
# print(prob)

# example = torch.multinomial(prob, num_samples=20, replacement=True, generator=generator)
# print(example)