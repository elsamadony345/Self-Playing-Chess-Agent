import torch 
import os 
from model import ChessNet
from predict import predict 
from trainer import train 
from  chess_mcts.self_play.self_play import selfPlay
if(torch.cuda.is_available()):
    device = "cuda"
elif(torch.backends.mps.is_available()):
    device = "mps" ;
else:
    device = "cpu"

model = ChessNet()
model.to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)
if os.path.exists("checkpoint.pth"):
    checkpoint = torch.load(
        "checkpoint.pth",
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    print("Checkpoint loaded successfully")
else:
    print("Starting training from scratch")
GAMES_PER_ITERATION = 10
EPOCHS_PER_ITERATION = 2
ITERATIONS = 100
policyValueNetwork = lambda board: predict(model , board )
for iteration in range(ITERATIONS):
    samples = []
    print(f"\nIteration {iteration + 1}/{ITERATIONS}")

    #samples = selfPlay(policyValueNetwork)
    for game in range(GAMES_PER_ITERATION):
            game_samples = selfPlay(policyValueNetwork)
            samples.extend(game_samples)
            print(
            f"Game {game + 1}/{GAMES_PER_ITERATION} | "
            f"Positions: {len(game_samples)} | "
            f"Outcome: {game_samples[0][2]}"
        )
print(len(samples))
print(device)
print("Game outcome:", samples[0][2])
model = train(model, samples, epochs=EPOCHS_PER_ITERATION, device=device , optimizer=optimizer)