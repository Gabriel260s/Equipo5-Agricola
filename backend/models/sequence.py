"""UD9: modelo secuencial (RNN, LSTM, GRU) para pronóstico de ET0 a 7 días."""
import torch.nn as nn

ENTRADA = 30
SALIDA = 7


class ModeloET0(nn.Module):
    """Red recurrente de 2 capas para predecir ET0 de los próximos 7 días."""

    def __init__(self, tipo: str = "gru", variables: int = 10, ocultas: int = 64):
        super().__init__()
        redes = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        tipo_norm = tipo.lower()
        if tipo_norm not in redes:
            raise ValueError(f"Tipo de modelo secuencial no soportado: {tipo}. Use rnn, lstm o gru.")
        self.tipo = tipo_norm
        self.rnn = redes[tipo_norm](
            variables, ocultas, num_layers=2, batch_first=True, dropout=0.2
        )
        self.salida = nn.Linear(ocultas, SALIDA)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.salida(h[:, -1])
