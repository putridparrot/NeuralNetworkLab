using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Serialization;
using NeuralNetworkLab.Activations;
using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Networks;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Export;

/// <summary>A trained network to take away: as C# that needs nothing else, or as JSON for any other program.</summary>
public static class NetworkExport
{
    private static readonly HashSet<string> Taken = ["values", "z", "as", "is", "in", "if", "do", "for", "int", "out", "ref", "new", "try", "base", "bool", "byte", "case", "char", "else", "enum", "goto", "lock", "long", "null", "this", "true", "uint", "void", "break", "catch", "class", "const", "event", "false", "fixed", "float", "sbyte", "short", "throw", "ulong", "using", "while", "object", "string", "return", "double", "decimal", "default", "static", "public", "private", "switch", "params", "checked", "unsafe", "abstract", "continue", "delegate", "explicit", "extern", "finally", "foreach", "implicit", "interface", "internal", "namespace", "operator", "override", "protected", "readonly", "sealed", "sizeof", "stackalloc", "struct", "typeof", "unchecked", "ushort", "virtual", "volatile"];

    /// <summary>Whether every weight is a real number. After training blows up they aren't, and there's nothing worth keeping.</summary>
    public static bool IsPossible(DenseNetwork network) => network.Parameters.All(p => p.Values.All(float.IsFinite));

    /// <summary>A name that can be a class: "Two moons" becomes TwoMoons.</summary>
    public static string ClassName(string text)
    {
        var name = string.Concat(Words(text).Select(w => char.ToUpperInvariant(w[0]) + w[1..]));
        return name.Length == 0 ? "Network" : char.IsAsciiDigit(name[0]) ? $"Network{name}" : name;
    }

    public static string CSharp(string className, ExperimentSpec spec, Dataset data, DenseNetwork network, int epochs)
    {
        className = ClassName(className);
        var asks = NetworkUse.Asks(spec);
        var arguments = Arguments(asks);
        var inputs = spec.Group == ProblemGroup.Table ? arguments : spec.CsvProblem is { } csv ? CsvInputs(csv, asks, arguments) : spec.SeriesProblem is { } series ? SeriesInputs(series, arguments) : spec.Features.Select(f => Expression(f, spec)).ToArray();
        var single = network.Output.NeuronCount == 1;
        var simple = network.Layers.Count == 1 && single && network.Memory is null;

        var code = new StringBuilder();
        code.AppendLine("using System;").AppendLine();
        code.AppendLine($"// {Plain(Problem.Name(spec.Problem))}, learnt in {epochs:N0} epochs. Made by Neural Network Lab.");
        foreach (var (ask, argument) in asks.Zip(arguments))
        {
            code.AppendLine($"// {argument}: {(Plain(ask.Name) == argument ? "" : $"\"{Plain(ask.Name)}\", ")}{(ask.AnyLevel ? "only the changes from one time to the next count. Back 1 is the latest, and next is the time being forecast." : ask.Choices is null ? $"learnt from {Number(ask.Min)} to {Number(ask.Max)}. Outside that it's guessing." : $"one of {string.Join(", ", ask.Choices.Select(Plain))}.")}");
        }

        code.AppendLine($"public static class {className}").AppendLine("{");
        code.AppendLine($"    /// <summary>{(single ? "Gives" : "Gives, in order:")} {Meaning(spec, data)}.</summary>");
        code.AppendLine($"    public static float{(single ? "" : "[]")} Predict({string.Join(", ", arguments.Zip(asks, (a, ask) => $"{(ask.Choices is null ? "float" : "string")} {a}"))})").AppendLine("    {");
        if (simple)
        {
            var layer = network.Layers[0];
            var terms = inputs.Select((input, i) => $"{Literal(layer.Weights[0, i])} * {(input.Contains(" * ") && !input.StartsWith("MathF") ? $"({input})" : input)}");
            code.AppendLine($"        var z = {string.Join(" + ", terms.Append(Literal(layer.Biases[0, 0])))};");
            code.AppendLine($"        return {Unscaled(spec, Formula(layer.Activation))};");
        }
        else
        {
            code.AppendLine($"        var values = new float[] {{ {string.Join(", ", inputs)} }};");
            if (network.Memory is not null)
            {
                code.AppendLine("        values = Remember(values);");
            }

            for (var l = 0; l < network.Layers.Count; l++)
            {
                var activation = network.Layers[l].Activation;
                code.AppendLine(activation == ActivationKind.Softmax
                    ? $"        values = Softmax(Layer(values, Weights{l + 1}, Biases{l + 1}, z => z));"
                    : network.Layers[l].Skips
                    ? $"        values = Add(values, Layer(values, Weights{l + 1}, Biases{l + 1}, z => {Formula(activation)}));"
                    : $"        values = Layer(values, Weights{l + 1}, Biases{l + 1}, z => {Formula(activation)});");
            }

            code.AppendLine($"        return {Unscaled(spec, single ? "values[0]" : "values")};");
        }

        code.AppendLine("    }");
        if (!simple)
        {
            AppendLayers(code, network);
        }

        return code.AppendLine("}").ToString().ReplaceLineEndings("\n");
    }

    /// <summary>The network as numbers: each layer's activation, a list of weights per neuron, and a bias per neuron.</summary>
    public static string Json(ExperimentSpec spec, Dataset data, DenseNetwork network, int epochs) => JsonSerializer.Serialize(new
    {
        problem = Problem.Name(spec.Problem),
        epochs,
        inputs = data.InputNames,
        outputs = data.OutputNames,
        // how to make the inputs from the file's columns, and the file's units from the output
        scaling = spec.CsvProblem is { } csv ? new
        {
            inputs = csv.Inputs.Select(i => i.Word is null
                ? (object)new { column = i.Column.Name, subtract = i.Average, thenDivideBy = i.Spread }
                : new { column = i.Column.Name, oneIfEqualTo = i.Word, otherwise = 0 }).ToArray(),
            output = csv.Answer is { } answer ? new { multiplyBy = answer.Spread, thenAdd = answer.Average } : null
        } : null,
        // the same for a forecast, whose inputs are the last few values, or the changes between them
        series = spec.SeriesProblem is { } series ? new
        {
            inputsAreChanges = series.Data.Changes,
            subtract = series.Average,
            thenDivideBy = series.Spread,
            otherInputs = series.Others.Count == 0 ? null : series.Others.SelectMany(o => Enumerable.Range(0, o.Steps).SelectMany(s => o.Words.Select(w => new
            {
                column = o.Column.Name,
                timesBack = o.Offset(s), // 0 is the time being forecast
                oneIfEqualTo = w, // for a word. The change, if inputs are changes, is taken after this
                subtract = o.Average,
                thenDivideBy = o.Spread
            }))).ToArray(),
            output = new { multiplyBy = series.Spread, thenAdd = series.Average, thenAddLatestValue = series.Data.Changes }
        } : null,
        // reads the first inputs one at a time: state = tanh(inputWeights * input + memoryWeights * state + biases), starting
        // from zeros. The first layer's inputs are then the last state, followed by any inputs after those
        memory = network.Memory is { } m ? new
        {
            steps = m.Steps,
            inputWeights = m.Weights.Values,
            memoryWeights = Rows(m.MemoryWeights),
            biases = m.Biases.Values
        } : null,
        layers = network.Layers.Select(l => new
        {
            activation = Activation.Name(l.Activation),
            formula = Activation.Formula(l.Activation),
            thenAddInputs = l.Skips ? true : (bool?)null, // a skip connection: each neuron adds the input with the same number
            weights = Rows(l.Weights),
            biases = l.Biases.Values
        })
    }, new JsonSerializerOptions { WriteIndented = true, DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping });

    private static float[][] Rows(Parameter weights) =>
        Enumerable.Range(0, weights.Rows).Select(r => Enumerable.Range(0, weights.Columns).Select(c => weights[r, c]).ToArray()).ToArray();

    /// <summary>The same sums as <see cref="Recurrent.Forward"/>, written out.</summary>
    private static void AppendMemory(StringBuilder code, Recurrent memory)
    {
        code.AppendLine().AppendLine($"    // Reads the first {memory.Steps} inputs one at a time. Each time, every neuron sees the new input and what they all said last time.");
        code.AppendLine($$"""
                private static float[] Remember(float[] inputs)
                {
                    var memory = new float[MemoryBiases.Length];
                    for (var step = 0; step < {{memory.Steps}}; step++)
                    {
                        var next = new float[memory.Length];
                        for (var n = 0; n < next.Length; n++)
                        {
                            var sum = MemoryBiases[n] + MemoryInputWeights[n] * inputs[step];
                            for (var m = 0; m < memory.Length; m++)
                            {
                                sum += MemoryWeights[n][m] * memory[m];
                            }

                            next[n] = MathF.Tanh(sum);
                        }

                        memory = next;
                    }

                    var outputs = new float[memory.Length + inputs.Length - {{memory.Steps}}];
                    for (var i = 0; i < outputs.Length; i++)
                    {
                        outputs[i] = i < memory.Length ? memory[i] : inputs[i - memory.Length + {{memory.Steps}}];
                    }

                    return outputs;
                }
            """);
        code.AppendLine().AppendLine($"    private static readonly float[] MemoryInputWeights = {{ {string.Join(", ", memory.Weights.Values.Select(Literal))} }};");
        code.AppendLine().AppendLine($"    private static readonly float[] MemoryBiases = {{ {string.Join(", ", memory.Biases.Values.Select(Literal))} }};").AppendLine();
        AppendRows(code, "MemoryWeights", memory.MemoryWeights);
    }

    private static void AppendRows(StringBuilder code, string name, Parameter weights)
    {
        code.AppendLine($"    private static readonly float[][] {name} =").AppendLine("    {");
        foreach (var row in Rows(weights))
        {
            code.AppendLine($"        new float[] {{ {string.Join(", ", row.Select(Literal))} }},");
        }

        code.AppendLine("    };");
    }

    private static void AppendLayers(StringBuilder code, DenseNetwork network)
    {
        code.AppendLine().AppendLine("    // Each neuron: its bias, plus every input times its weight, then the layer's activation.");
        code.AppendLine("""
                private static float[] Layer(float[] inputs, float[][] weights, float[] biases, Func<float, float> activation)
                {
                    var outputs = new float[biases.Length];
                    for (var n = 0; n < outputs.Length; n++)
                    {
                        var sum = biases[n];
                        for (var i = 0; i < inputs.Length; i++)
                        {
                            sum += weights[n][i] * inputs[i];
                        }

                        outputs[n] = activation(sum);
                    }

                    return outputs;
                }
            """);
        if (network.Output.Activation == ActivationKind.Softmax)
        {
            code.AppendLine().AppendLine("""
                    // Scores to chances that add up to 1.
                    private static float[] Softmax(float[] scores)
                    {
                        var max = float.NegativeInfinity;
                        foreach (var score in scores)
                        {
                            max = MathF.Max(max, score);
                        }

                        var total = 0f;
                        for (var i = 0; i < scores.Length; i++)
                        {
                            scores[i] = MathF.Exp(scores[i] - max);
                            total += scores[i];
                        }

                        for (var i = 0; i < scores.Length; i++)
                        {
                            scores[i] /= total;
                        }

                        return scores;
                    }
                """);
        }

        if (network.Layers.Any(l => l.Skips))
        {
            code.AppendLine().AppendLine("    // A skip connection: what went into a layer is added to what came out.");
            code.AppendLine("""
                    private static float[] Add(float[] inputs, float[] outputs)
                    {
                        for (var n = 0; n < outputs.Length; n++)
                        {
                            outputs[n] += inputs[n];
                        }

                        return outputs;
                    }
                """);
        }

        if (network.Memory is { } memory)
        {
            AppendMemory(code, memory);
        }

        for (var l = 0; l < network.Layers.Count; l++)
        {
            var layer = network.Layers[l];
            code.AppendLine();
            AppendRows(code, $"Weights{l + 1}", layer.Weights);
            code.AppendLine();
            code.AppendLine($"    private static readonly float[] Biases{l + 1} = {{ {string.Join(", ", layer.Biases.Values.Select(Literal))} }};");
        }
    }

    private static string Meaning(ExperimentSpec spec, Dataset data) => spec.Group switch
    {
        ProblemGroup.Curve => "y",
        ProblemGroup.Forecast => $"the next {Plain(data.OutputNames[0])}",
        _ when data.OutputNames.Count > 1 => string.Join(", ", data.OutputNames.Select(Plain)),
        ProblemGroup.Classification => "how likely it is to be blue",
        ProblemGroup.Csv when data.IsClassification => $"how likely {Plain(spec.CsvOrExample.Answer)} is to be {Plain(spec.CsvOrExample.Groups[1])}",
        ProblemGroup.Gate => "the gate's answer: 0.5 or more means 1",
        _ => Plain(data.OutputNames[0])
    };

    /// <summary>A column is scaled the way it was for training, and a word becomes 1 or 0.</summary>
    private static string[] CsvInputs(CsvProblem csv, IReadOnlyList<AskedValue> asks, string[] arguments)
    {
        var argument = asks.Zip(arguments).ToDictionary(a => a.First.Name, a => a.Second);
        return csv.Inputs.Select(i => i.Word is null
            ? $"(({argument[i.Column.Name]} - {Literal(i.Average)}) / {Literal(i.Spread)})"
            : $"({argument[i.Column.Name]} == {Quoted(i.Word)} ? 1f : 0f)").ToArray();
    }

    /// <summary>Each value scaled, or the change from one to the next: the same sums as <see cref="SeriesProblem.Encode"/>, written out.</summary>
    private static string[] SeriesInputs(SeriesProblem series, string[] arguments)
    {
        string Scaled(string value, float average, float spread) => $"(({value} - {Literal(average)}) / {Literal(spread)})";
        var changes = series.Data.Changes;
        var inputs = Enumerable.Range(0, series.Data.Back).Select(i => Scaled(changes ? $"{arguments[i + 1]} - {arguments[i]}" : arguments[i], series.Average, series.Spread)).ToList();
        var from = series.Needed;
        foreach (var other in series.Others)
        {
            for (var step = 0; step < other.Steps; step++)
            {
                foreach (var word in other.Words)
                {
                    string Value(int i) => word is null ? arguments[from + i] : $"({arguments[from + i]} == {Quoted(word)} ? 1f : 0f)";
                    var value = changes ? $"{Value(step + 1)} - {Value(step)}" : Value(step);
                    inputs.Add(word is null ? Scaled(value, other.Average, other.Spread) : changes ? $"({value})" : value);
                }
            }

            from += other.Offsets.Count;
        }

        return [.. inputs];
    }

    private static string Unscaled(ExperimentSpec spec, string output) =>
        spec.SeriesProblem is { } series ? $"({output}) * {Literal(series.Spread)} + {Literal(series.Average)}{(series.Data.Changes ? " + back1" : "")}" :
        spec.CsvProblem?.Answer is { } answer ? $"({output}) * {Literal(answer.Spread)} + {Literal(answer.Average)}" : output;

    private static string Expression(InputFeature feature, ExperimentSpec spec)
    {
        var x1 = spec.Group == ProblemGroup.Curve ? "x" : "x1";
        return feature switch
        {
            InputFeature.X1 => x1,
            InputFeature.X2 => "x2",
            InputFeature.X1Squared => $"{x1} * {x1}",
            InputFeature.X2Squared => "x2 * x2",
            InputFeature.X1TimesX2 => "x1 * x2",
            InputFeature.SinX1 => $"MathF.Sin(MathF.PI * {x1})",
            _ => "MathF.Sin(MathF.PI * x2)"
        };
    }

    /// <summary>The same sums as <see cref="Activation.Apply"/>, written out.</summary>
    private static string Formula(ActivationKind kind) => kind switch
    {
        ActivationKind.Sigmoid => "1 / (1 + MathF.Exp(-z))",
        ActivationKind.Tanh => "MathF.Tanh(z)",
        ActivationKind.ReLU => "MathF.Max(0, z)",
        ActivationKind.LeakyReLU => "z > 0 ? z : 0.01f * z",
        ActivationKind.Elu => "z > 0 ? z : MathF.Exp(z) - 1",
        ActivationKind.Gelu => "0.5f * z * (1 + MathF.Tanh(MathF.Sqrt(2 / MathF.PI) * (z + 0.044715f * z * z * z)))",
        _ => "z"
    };

    /// <summary>The asked values as C# names, all different: "Carry in" becomes carryIn.</summary>
    private static string[] Arguments(IReadOnlyList<AskedValue> asks)
    {
        var names = new List<string>();
        foreach (var ask in asks)
        {
            var name = ClassName(ask.Name.Replace('₁', '1').Replace('₂', '2'));
            name = char.ToLowerInvariant(name[0]) + name[1..];
            while (Taken.Contains(name) || names.Contains(name))
            {
                name += "_";
            }

            names.Add(name);
        }

        return [.. names];
    }

    private static IEnumerable<string> Words(string text) =>
        string.Concat(text.Select(c => char.IsAsciiLetterOrDigit(c) ? c : ' ')).Split(' ', StringSplitOptions.RemoveEmptyEntries);

    // names can come from a file someone else made: one that breaks out of its comment would become code
    private static string Plain(string text) => string.Concat(text.Select(c => char.IsLetterOrDigit(c) || c is ' ' or '-' or '.' ? c : ' ')).Trim();
    // the same goes for a word that has to be matched exactly: anything unusual is written as its code
    private static string Quoted(string text) => $"\"{string.Concat(text.Select(c => char.IsAsciiLetterOrDigit(c) || c is ' ' or '-' or '.' or ',' or '_' ? c.ToString() : $"\\u{(int)c:x4}"))}\"";
    private static string Number(float value) => value.ToString(CultureInfo.InvariantCulture);
    private static string Literal(float value) => value < 0 ? $"({Number(value)}f)" : $"{Number(value)}f";
}
