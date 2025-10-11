using Avalonia.Controls;
using Avalonia.Interactivity;
using Avalonia.Platform.Storage;
using Avalonia.VisualTree;
using MedVisionAI.Models;
using MedVisionAI.Utils;
using SkiaSharp;
using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace MedVisionAI.Views
{
    public partial class MainView : UserControl
    {
        public ObservableCollection<SeriesGroup> SeriesGroups { get; set; } = [];

        private Series? _selectedSeries;
        public Series? SelectedSeries
        {
            get => _selectedSeries;
            set
            {
                _selectedSeries = value;
                CurrentImageIndex = 0;
                LoadCurrentImage();
            }
        }

        private int CurrentImageIndex = 0;
        private bool Invert = false;
        private float Contrast = 1f;
        private SKBitmap? OriginalBitmap;
        private readonly object _lockImageDraw = new();
        private readonly SemaphoreSlim _lockUpload = new(1, 1);

        private readonly Queue<IStorageItem> _zipTasks = new();

        private readonly SeriesStorage _seriesStorage;

        public MainView()
        {
            InitializeComponent();
            DataContext = this;

            _seriesStorage = new SeriesStorage(Consts.PathStorageFolder);
            LoadGroupedSeries(_seriesStorage.LoadSeriesFromDisk());

            foreach (var server in Consts.Servers.Keys)
                ServerPicker.Items.Add(server);

            if (ServerPicker.Items.Count > 0)
                ServerPicker.SelectedIndex = 0;
        }

        private void OnCanvasPaint(object? sender, Avalonia.Controls.Skia.SKCanvasEventArgs e)
        {
            lock (_lockImageDraw)
            {
                var canvas = e.Canvas;
                canvas.Clear(SKColors.Turquoise);

                if (OriginalBitmap == null)
                    return;

                var canvasWidth = (float)BorderConteinerImage.Bounds.Width;
                var canvasHeight = (float)BorderConteinerImage.Bounds.Height;

                float scale = Math.Min((float)canvasWidth / OriginalBitmap.Width, (float)canvasHeight / OriginalBitmap.Height);

                float displayWidth = OriginalBitmap.Width * scale;
                float displayHeight = OriginalBitmap.Height * scale;

                Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() =>
                {
                    ImageCanvas.Width = displayWidth;
                    ImageCanvas.Height = displayHeight;
                });

                var destRect = new SKRect(0, 0, displayWidth, displayHeight);

                using var paint = new SKPaint();

                float c = Contrast;
                float avgLum = 0.5f * (1 - c);
                float tContrast = c + 1;

                paint.ColorFilter = SKColorFilter.CreateColorMatrix(
                [
                    tContrast,0,0,0,avgLum,
                    0,tContrast,0,0,avgLum,
                    0,0,tContrast,0,avgLum,
                    0,0,0,1,0
                ]);

                if (Invert)
                {
                    var invertFilter = SKColorFilter.CreateColorMatrix(
                    [
                        -1f,0,0,0,1f,
                        0,-1f,0,0,1f,
                        0,0,-1f,0,1f,
                        0,0,0,1,0
                    ]);
                    paint.ColorFilter = SKColorFilter.CreateCompose(invertFilter, paint.ColorFilter);
                }

                canvas.DrawBitmap(OriginalBitmap, destRect, paint);
            }
        }

        private void OnInvertClicked(object? sender, RoutedEventArgs e)
        {
            Invert = !Invert;
            ImageCanvas.InvalidateVisual();
        }

        private void LoadCurrentImage()
        {
            lock (_lockImageDraw)
            {
                OriginalBitmap?.Dispose();
                if (SelectedSeries == null || SelectedSeries.Images.Count == 0)
                {
                    OriginalBitmap = null;
                    ImageCanvas.InvalidateVisual();
                    return;
                }

                CurrentImageIndex = Math.Clamp(CurrentImageIndex, 0, SelectedSeries.Images.Count - 1);
                string patch = SelectedSeries.GetPatchImage(Consts.PathStorageFolder, SelectedSeries.Images[CurrentImageIndex]);
                OriginalBitmap = SKBitmap.Decode(patch);
                ImageCanvas.InvalidateVisual();

                string text = $"Серия: {SelectedSeries.Name}, изображение {CurrentImageIndex + 1}\n";

                if (SelectedSeries.AIResult.IsNotError)
                {
                    text += $"Класс: {SelectedSeries.AIResult?.FirstModelAI?.RussianClassDescription ?? "-"}, " +
                            $"Вероятность: {SelectedSeries.AIResult?.FirstModelAI?.Prob}, " +
                            $"Время анализа: {SelectedSeries.AIResult?.FirstModelAI?.Duration} сек";
                }
                else
                {
                    text += $"Ошибка: {SelectedSeries.AIResult.Error ?? "-"}";
                }

                AnalysisText.Text = text;

                ImageSlider.Minimum = 0;
                ImageSlider.Maximum = SelectedSeries.Images.Count - 1;
                ImageSlider.Value = CurrentImageIndex;
            }
        }

        private void LoadGroupedSeries(IEnumerable<Series> seriesList)
        {
            SeriesGroups.Clear();
            var grouped = seriesList.GroupBy(s => s.Created.Date).OrderBy(g => g.Key);
            foreach (var g in grouped)
                SeriesGroups.Add(new SeriesGroup(g.Key.ToString("yyyy-MM-dd"), [.. g.OrderBy(s => s.Created)]));
        }

        private void OnDeleteItemClicked(object? sender, Avalonia.Interactivity.RoutedEventArgs e)
        {
            if (sender is Button btn && btn.CommandParameter is Series series)
            {
                RemoveSeries(series);
                _seriesStorage.RemoveSeries(series);
                AnalysisText.Text = "";
            }
        }

        private void RemoveSeries(Series series)
        {
            string groupDate = series.Created.Date.ToString("yyyy-MM-dd");
            var group = SeriesGroups.FirstOrDefault(g => g.Date == groupDate);

            if (group != null)
            {
                group.Remove(series);
                if (group.Count == 0)
                    SeriesGroups.Remove(group);
            }
        }

        private async void OnSelectZipClicked(object? sender, RoutedEventArgs e)
        {

            var window = (TopLevel)this.VisualRoot!;
            var storageProvider = window.StorageProvider;

            var options = new FilePickerOpenOptions
            {
                Title = "Выберите ZIP файлы",
                AllowMultiple = true,
                FileTypeFilter =
                [
                    new FilePickerFileType("ZIP файлы") { Patterns = ["*.zip"] }
                ]
            };

            var result = await storageProvider.OpenFilePickerAsync(options);

            if (result == null || result.Count == 0) return;
            foreach (var zip in result)
                _zipTasks.Enqueue(zip);
            _ = Task.Run(async () => await UploadsZip());
        }

        private async Task UploadsZip()
        {
            await _lockUpload.WaitAsync();
            if (_zipTasks.Count == 0) return;
            await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() => LoadingStatus.IsVisible = true);
            while (_zipTasks.TryDequeue(out IStorageItem? item))
            {
                if (item is not IStorageFile storageFile) continue;
                try
                {
                    string baseText = $"Файл [{item.Name}]: ";
                    await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() => LoadingStatusText.Text = baseText + "Идет загрузка на сервер");
                    var resultUpload = await SeriesUploadServer.UploadServer(storageFile, Consts.Servers[ServerPicker.SelectedItem?.ToString()!]);
                    await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() => LoadingStatusText.Text = baseText + "Идет конвертация файлов");
                    var seriesData = await Task.Run(() => _seriesStorage.AddSeries(storageFile, resultUpload));
                    foreach (var s in seriesData)
                        await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() => AddNewSeries(s));
                }
                catch (Exception er)
                {
                    _ = ShowErrorAsync($"Не удалось загрузить ZIP: {er.Message}");
                }
            }
            await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() => LoadingStatus.IsVisible = false);
            _lockUpload.Release();
        }

        private void AddNewSeries(Series newSeries)
        {
            string groupDate = newSeries.Created.Date.ToString("yyyy-MM-dd");
            var group = SeriesGroups.FirstOrDefault(g => g.Date == groupDate);
            if (group == null)
                SeriesGroups.Add(new SeriesGroup(groupDate, [newSeries]));
            else
            {
                var insertIndex = group.TakeWhile(s => s.Created <= newSeries.Created).Count();
                group.Insert(insertIndex, newSeries);
            }
        }

        private async void OnExportClicked(object? sender, RoutedEventArgs e)
        {
            var window = (TopLevel)this.VisualRoot!;
            var storageProvider = window.StorageProvider;

            var options = new FilePickerSaveOptions
            {
                Title = "Сохранить CSV",
                DefaultExtension = "csv",
                SuggestedFileName = $"export_{DateTime.Now:yyyyMMdd_HHmmss}.csv",
                FileTypeChoices =
                [
                    new FilePickerFileType("CSV файлы") { Patterns = ["*.csv"] }
                ]
            };

            var result = await storageProvider.SaveFilePickerAsync(options);
            if (result == null) return;

            using var s = await result.OpenWriteAsync();
            using var sw = new StreamWriter(s);
            sw.WriteLine("series_uid;probability_of_pathology;pathology;processing_status;time_of_processing;расшифровка класса;дата и время");

            foreach (var group in SeriesGroups)
            {
                foreach (var series in group)
                {
                    string line = $"{series.Name};" +
                                  $"{(series.AIResult?.FirstModelAI?.Prob ?? 0):0.000};" +
                                  $"{series.AIResult?.FirstModelAI?.ClassIndex};" +
                                  $"{(series.State <= 1 ? "Success" : "Failure")};" +
                                  $"{(series.AIResult?.FirstModelAI?.Duration ?? 0):0.00};" +
                                  $"{(series.AIResult?.FirstModelAI?.RussianClassDescription ?? "-")};" +
                                  $"{series.Created}";
                    sw.WriteLine(line);
                }
            }
        }

        private void OnOpenStorageClicked(object? sender, RoutedEventArgs e)
        {
            string folderPath = Consts.PathStorageFolder;
            if (Directory.Exists(folderPath))
                System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo { FileName = folderPath, UseShellExecute = true });
        }

        private void OnImageSlider(object? sender, Avalonia.Controls.Primitives.RangeBaseValueChangedEventArgs e)
        {
            if (_selectedSeries == null) return;

            CurrentImageIndex = (int)ImageSlider.Value;
            LoadCurrentImage();
        }

        private void OnContrastSlider(object? sender, Avalonia.Controls.Primitives.RangeBaseValueChangedEventArgs e)
        {
            Contrast = (float)ContrastSlider.Value;
            ImageCanvas.InvalidateVisual();
        }

        private void ListBox_SelectionChanged(object? sender, Avalonia.Controls.SelectionChangedEventArgs e)
        {
            var selectedListBox = sender as ListBox;
            var selected = selectedListBox?.SelectedItem;
            if (selected == null) return;
            var listBoxes = SeriesItemsControl.GetVisualDescendants().OfType<ListBox>();
            foreach (var lb in listBoxes)
            {
                if (lb != selectedListBox)
                    lb.SelectedItem = null;
            }

            SelectedSeries = selected as Series;
        }

        public async Task ShowErrorAsync(string message, int durationMs = 10000)
        {
            await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() =>
            {
                TextError.Text = message;
                BorderError.IsVisible = true;
            });
            await Task.Delay(durationMs);
            await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() =>
            {
                BorderError.IsVisible = false;
            });
        }
    }
}
