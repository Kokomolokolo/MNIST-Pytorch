import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import time

# device config

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
# hyper-params
def get_config():
    return {"input_size": 784,
        "hidden_size": 500,
        "num_classes": 10,
        "num_epochs":2,
        "batch_size":100,
        "learning_rate": 0.001
        }
def load_dataset():
    # MNIST dataset
    train_dataset = torchvision.datasets.MNIST(root='./data',
                                            train=True,
                                            transform=transforms.ToTensor(),
                                            download=True)

    test_dataset = torchvision.datasets.MNIST(root='./data',
                                            train=False,
                                            transform=transforms.ToTensor(),)
    
    return train_dataset, test_dataset
def get_data_loaders(train_dataset, test_dataset, batch_size):
    # data loaders
    train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                            batch_size=batch_size,
                                            shuffle=True)

    test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                            batch_size=batch_size,
                                            shuffle=False)
    
    return train_loader, test_loader

# examples = iter(test_loader)
# # unpacks in x und y
# example_data, example_targets = next(examples)
# for i in range(6):
#     plt.subplot(2,3,i+1)
#     plt.imshow(example_data[i][0], cmap='gray')
# plt.show()

class Josh(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes): # braucht self, sonst flexibel
        super(Josh, self).__init__() # richtet basisconfig von nn.Modele auch hier ein
        self.l1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x): # braucht self und x
        out = self.l1(x) # rechtet lineare transformation
        out = self.relu(out)
        out = self.l2(out)
        # no softmax etc.
        return out
    
def create_model(device, config):
    model = Josh(config["input_size"], config["hidden_size"], config["num_classes"]).to(device)
    return model

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    for i, (images, labels) in enumerate(train_loader):
        images = images.reshape(-1, 28*28).to(device) # muss wohl so ein, um batch size zu erkennen
        labels = labels.to(device)

        # forward und loss calc (is short for calculator)
        outputs = model(images)
        loss = criterion(outputs, labels) # die outputs von dem model mit den echten labels ergeben einen loss

        # backwards and optimize
        loss.backward()
        optimizer.step()
        optimizer.zero_grad() # clear the gradients

        if (i+1) % 100 == 0:
            print(f'Loss: {loss.item():.4f}')

def train_model(model, train_loader, criterion, optimizer, device, num_epochs):
    print('Started Training')
    print("-" * 60)

    total_start_time = time.time()

    for epoch in range(num_epochs):
        train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch [{epoch+1}/{num_epochs}]")
    
    total_time = time.time()- total_start_time 

    print("-" * 60)
    print(f'Finished Training in {total_time:.2f}s ({total_time/60:.2f} min)')
    print(f'Average time per epoch: {total_time/num_epochs:.2f}s')
# loss und optimizer


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Using {device}")

    config = get_config()

    train_dataset, test_dataset = load_dataset()
    train_loader, test_loader = get_data_loaders(train_dataset, test_dataset, config["batch_size"])

    model = create_model(device, config)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    train_model(model, train_loader, criterion, optimizer, device, config["num_epochs"])

    PATH = "./josh.pth"
    print("Saving model to {PATH}")
    torch.save(model.state_dict(), PATH)

    eval(test_loader, device, config)




def eval(test_loader,device, config):
    
    model = load_model(device, config)
    model.eval()

    
    with torch.no_grad():
        n_correct = 0
        n_samples = len(test_loader.dataset)

        for images, labels in test_loader:
            images = images.reshape(-1, 28*28).to(device)
            labels = labels.to(device)

            outputs = model(images)

            #max return (outpul_value, index)
            _, prediced = torch.max(outputs, 1)
            n_correct += (prediced == labels).sum().item()
        acc = n_correct / n_samples
        print(f"Accuracy of {n_samples} test images: {100*acc} %")

def load_model(device, config):
    loaded_model = create_model(device, config)
    loaded_model.load_state_dict(torch.load('josh.pth', weights_only=False))
    loaded_model.to(device)
    return loaded_model

if __name__ == "__main__":
    main()