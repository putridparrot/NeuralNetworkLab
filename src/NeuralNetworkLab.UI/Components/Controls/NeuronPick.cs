namespace NeuralNetworkLab.Components.Controls;

/// <summary>A neuron picked in the diagram, and the weight if one of its lines was.</summary>
/// <param name="Layer">0 is the first hidden layer (or the output, without any).</param>
public readonly record struct NeuronPick(int Layer, int Neuron, int? Input = null);
