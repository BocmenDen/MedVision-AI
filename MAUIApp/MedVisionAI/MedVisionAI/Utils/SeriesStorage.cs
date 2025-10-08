using MedVisionAI.Models;
using System.Text.Json;

namespace MedVisionAI.Utils
{
    public class SeriesStorage
    {
        private const string JSON_FILE = "series.json";
        private string Path { get; init; }
        private SeriesLoader _seriesLoader { get; init; }

        public SeriesStorage(string path)
        {
            Path = path;
            if (!Directory.Exists(path))
                Directory.CreateDirectory(path);
            _seriesLoader = new(path);
        }

        public List<Series> LoadSeriesFromDisk()
        {
            List<Series> result = [];
            foreach (var dir in Directory.EnumerateDirectories(Path))
            {
                try
                {
                    string jsonPath = System.IO.Path.Combine(dir, JSON_FILE);
                    if (!File.Exists(jsonPath))
                        continue;

                    string json = File.ReadAllText(jsonPath);
                    var series = JsonSerializer.Deserialize<Series>(json);
                    if (series != null)
                        result.Add(series);
                }
                catch
                {
                }
            }
            return result;
        }

        public List<Series> AddSeries(string pathZip, Dictionary<string, AIResult> seriesData) => [.. _seriesLoader.LoadSeries(pathZip).Select(seriesFolder =>
            {
                var series = new Series
                {
                    Name = seriesFolder.Name,
                    Path = ReplacePatch(Path, seriesFolder.Path),
                    Images = [.. Directory.GetFiles(seriesFolder.Path, "*.png").Select(x => ReplacePatch(seriesFolder.Path, x)).OrderBy(f => f)],
                    AIResult = seriesData.FirstOrDefault(x => x.Key == seriesFolder.Name).Value
                };
                string jsonPath = System.IO.Path.Combine(seriesFolder.Path, JSON_FILE);
                File.WriteAllText(jsonPath, JsonSerializer.Serialize(series));
                return series;
            })];

        private static string ReplacePatch(string basePatch, string patchReplace) => patchReplace.Replace(basePatch, "").Replace("\\", "").Replace("/", "");

        public void RemoveSeries(Series item)
        {
            Directory.Delete(item.Path, recursive: true);
        }
    }
}
