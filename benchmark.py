import torch
import time
from model import ChessNet
from predict import predict
from chess_mcts.self_play.self_play import selfPlay

numberOfThreads = 6
torch.set_num_threads(numberOfThreads)

device = "cpu"
model = ChessNet().to(device)
model.eval()

policyValueNetwork = lambda board: predict(model, board)

total_positions = 0
total_time = 0

for i in range(3):
    start = time.perf_counter()

    samples = selfPlay(policyValueNetwork)

    elapsed = time.perf_counter() - start

    total_positions += len(samples)
    total_time += elapsed

    print(f"Game {i+1}")
    print(f"Positions: {len(samples)}")
    print(f"Time: {elapsed:.2f}s")
    print(f"Positions/sec: {len(samples)/elapsed:.2f}")

print(f"Average positions/sec: {total_positions/total_time:.2f}")
print(f"number Of Threads : ${numberOfThreads}")