import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# device config

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
# hyper-params
input_size = 784
hidden_size = 500
num_classes = 10
num_epochs = 2
batch_size = 100
learning_rate = 0.001

# MNIST dataset
train_dataset = torchvision.datasets.MNIST(root='./data',
                                          train=True,
                                          transform=transforms.ToTensor(),
                                          download=True)

test_dataset = torchvision.datasets.MNIST(root='./data',
                                          train=False,
                                          transform=transforms.ToTensor(),)

# data loaders
train_loader = torch.utils.data.DataLoader(dataset=train_dataset,
                                           batch_size=batch_size,
                                           shuffle=True)

test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                          batch_size=batch_size,
                                          shuffle=False)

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
    
model = Josh(input_size, hidden_size, num_classes).to(device)

# loss und optimizer
critertion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

n_total_steps = len(train_loader)
for epoch in range(num_epochs): # eine epoch ist einmal durch das dataset gehen
    for i, (images, labels) in enumerate(train_loader):
        images = images.reshape(-1, 28*28).to(device) # muss wohl so ein, um batch size zu erkennen
        labels = labels.to(device)

        # forward und loss calc (is short for calculator)
        outputs = model(images)
        loss = critertion(outputs, labels) # die outputs von dem model mit den echten labels ergeben einen loss

        # backwards and optimize
        loss.backward()
        optimizer.step()
        optimizer.zero_grad() # clear the gradients

        if (i+1) % 100 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Step {i+1}/{n_total_steps}, Loss: {loss.item():.4f}')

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