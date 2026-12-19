import torch 
from dataset import ChessDataset
from torch.utils.data import DataLoader


def train(model ,samples , epochs , device , optimizer): 
    model.to(device)
    model.train()
    dataset = ChessDataset(samples)
    loader = DataLoader(dataset, batch_size=128 , shuffle=True)
    policy_criterion = torch.nn.CrossEntropyLoss()
    value_criterion = torch.nn.MSELoss()
    for epoch in range(epochs):
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        for boards, target_policy, target_value in loader:
            boards = boards.to(device)
            target_policy = target_policy.to(device)
            target_value = target_value.to(device)

            optimizer.zero_grad()

            predicted_policy, predicted_value = model(boards)

            policy_loss = policy_criterion(predicted_policy, target_policy)
            value_loss = value_criterion(predicted_value, target_value)

            loss = policy_loss + value_loss

            loss.backward()
            optimizer.step()
            batch_size = boards.size(0)
            total_loss += loss.item() * batch_size
            total_policy_loss += policy_loss.item() * batch_size
            total_value_loss += value_loss.item() * batch_size
        avg_loss = total_loss / len(dataset)
        avg_policy_loss = total_policy_loss / len(dataset)
        avg_value_loss = total_value_loss / len(dataset)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Policy: {avg_policy_loss:.4f} | Value: {avg_value_loss:.4f}")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": avg_loss
        }, "checkpoint.pth")
    return model