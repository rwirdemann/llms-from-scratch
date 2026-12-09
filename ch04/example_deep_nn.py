from torch import nn
import torch


class ExampleDeepNeuralNetworl(nn.Module):
    def __init__(self, layer_sizes, use_shortcut):
        super().__init__()
        self.use_shortcut = use_shortcut
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(layer_sizes[0], layer_sizes[1]), nn.GELU()),
                nn.Sequential(nn.Linear(layer_sizes[1], layer_sizes[2]), nn.GELU()),
                nn.Sequential(nn.Linear(layer_sizes[2], layer_sizes[3]), nn.GELU()),
                nn.Sequential(nn.Linear(layer_sizes[3], layer_sizes[4]), nn.GELU()),
                nn.Sequential(nn.Linear(layer_sizes[4], layer_sizes[5]), nn.GELU()),
            ]
        )

        def forward(self, x):
            for layer in self.layers:
                layer_output = layer(x)
                if self.use_shortcut and x.shape == layer_output.shape:
                    x = x + layer_output
                else:
                    x = layer_output

            return x

        def print_gradients(model, x):
            output = model(x)
            target = torch.tensor([[0.0]])  # willkürlicher zielwerte

            # abweichung vom zielwert
            # mittlerer quadratischer fehler: (output-0)^2
            loss = nn.MSELoss()
            loss = loss(output, target)

            loss.backward()

            for name, param in model.named_parameters():
                if "weight" in name:
                    # Print the mean absolute gradient of the weights
                    print(
                        f"{name} has gradient mean of {param.grad.abs().mean().item()}"
                    )
