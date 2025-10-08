using CommunityToolkit.Maui.Extensions;
using MedVisionAI.Models;
using MedVisionAI.Utils;
using Microsoft.Maui.ApplicationModel;
using SkiaSharp;
using SkiaSharp.Views.Maui;
using System.Collections.ObjectModel;
using System.Text;
#if WINDOWS
using Windows.Storage;
using Windows.Storage.Pickers;
#endif

namespace MedVisionAI
{
    public partial class MainPage : FlyoutPage
    {
        public ObservableCollection<SeriesGroup> SeriesGroups { get; set; } = new();

        private Series? _selectedSeries;
        public Series SelectedSeries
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
        private float Contrast = 1.0f;
        private SKBitmap? OriginalBitmap;

        private SeriesStorage _seriesStorage;

        public MainPage()
        {
            _seriesStorage = new SeriesStorage(Consts.PathStorageFolder);
            LoadGroupedSeries(_seriesStorage.LoadSeriesFromDisk());
            InitializeComponent();
            BindingContext = this;
            foreach (var server in Consts.Servers.Keys)
                ServerPicker.Items.Add(server);
            if (ServerPicker.Items.Count > 0)
                ServerPicker.SelectedIndex = 0;
        }

        protected override void OnAppearing()
        {
            base.OnAppearing();
            if (rootGridPage != null)
            {
                rootGridPage.SizeChanged += MainPage_SizeChanged;
            }
        }

        private void MainPage_SizeChanged(object? sender, EventArgs e)
        {
            const int pivot = 1000;
            const int step = 200;

            bool currentState = FlyoutLayoutBehavior == FlyoutLayoutBehavior.Popover;
            bool newState;
            if (currentState)
            {
                newState = rootGridPage.Width < (pivot + step);
            }
            else
            {
                newState = rootGridPage.Width < (pivot - step);
            }

            if (newState == currentState) return;

            if (newState)
                FlyoutLayoutBehavior = FlyoutLayoutBehavior.Popover;
            else
                FlyoutLayoutBehavior = FlyoutLayoutBehavior.Split;
        }

        private async void OnSelectZipClicked(object sender, EventArgs e)
        {

            var result = await FilePicker.Default.PickMultipleAsync(new PickOptions
            {
                FileTypes = Consts.Zip,
                PickerTitle = "Выберите ZIP файл с сериями"
            });

            if (result == null) return;

            var popup = new LoadingPopup("Начинаю загрузку");
            popup.Resources = Resources;
            this.ShowPopup(popup);
            StringBuilder stringBuilder = new StringBuilder();

            foreach (var zip in result)
            {
                try
                {
                    string zipName = Path.GetFileName(zip.FullPath);
                    popup.UpdateMessage($"Архив [{zipName}] -> Пожалуста подождите, данные загружаются на сервер");
                    var resultUpload = await SeriesUploadServer.UploadServer(zip.FullPath, Consts.Servers[ServerPicker.SelectedItem?.ToString()!]);
                    popup.UpdateMessage($"Архив [{zipName}] -> Данные на сервер загружены, идёт процесс конвертации данных для отображения.");
                    var seriesData = await Task.Run(() => _seriesStorage.AddSeries(zip.FullPath, resultUpload));

                    foreach (var s in seriesData)
                        AddNewSeries(s);
                }
                catch (Exception ex)
                {
                    stringBuilder.AppendLine($"Не удалось загрузить ZIP: {ex.Message}");
                }
            }

            string errorMessage = stringBuilder.ToString();
            if (!string.IsNullOrWhiteSpace(errorMessage))
            {
                await DisplayAlert("Ошибка", errorMessage, "OK");
            }
            await popup.CloseAsync();
        }

        private void OnCanvasPaint(object sender, SKPaintSurfaceEventArgs e)
        {
            var canvas = e.Surface.Canvas;
            canvas.Clear(SKColors.Black);

            if (OriginalBitmap == null) return;

            int canvasWidth = e.Info.Width;
            int canvasHeight = e.Info.Height;

            int imageWidth = OriginalBitmap.Width;
            int imageHeight = OriginalBitmap.Height;

            float scaleX = (float)canvasWidth / imageWidth;
            float scaleY = (float)canvasHeight / imageHeight;

            float scale = Math.Min(scaleX, scaleY);

            float displayWidth = imageWidth * scale;
            float displayHeight = imageHeight * scale;

            float left = (canvasWidth - displayWidth) / 2f;
            float top = (canvasHeight - displayHeight) / 2f;

            var destRect = new SKRect(left, top, left + displayWidth, top + displayHeight);

            using var paint = new SKPaint();

            float c = Contrast;
            float offset = Invert ? 255f : 0f;

            float translatedContrast = c + 1;
            float averageLuminance = 0.5f * (1 - c);

            paint.ColorFilter = SKColorFilter.CreateColorMatrix(new float[]
            {
                translatedContrast, 0, 0, 0, averageLuminance,
                0, translatedContrast, 0, 0, averageLuminance,
                0, 0, translatedContrast, 0, averageLuminance,
                0, 0, 0, 1, 0
            });

            if (Invert)
            {
                var filter = SKColorFilter.CreateColorMatrix(new float[20] { -1f, 0f, 0f, 0f, 1f, 0f, -1f, 0f, 0f, 1f, 0f, 0f, -1f, 0f, 1f, 0f, 0f, 0f, 1f, 0f });
                paint.ColorFilter = SKColorFilter.CreateCompose(filter, paint.ColorFilter);
            }
            canvas.DrawBitmap(OriginalBitmap, destRect, paint);
        }

        private void OnImageSliderChanged(object sender, ValueChangedEventArgs e)
        {
            if (SelectedSeries == null) return;
            CurrentImageIndex = (int)e.NewValue;
            LoadCurrentImage();
        }

        private void OnContrastChanged(object sender, ValueChangedEventArgs e)
        {
            Contrast = (float)e.NewValue;
            ImageCanvas.InvalidateSurface();
        }

        private void OnInvertClicked(object sender, EventArgs e)
        {
            Invert = !Invert;
            ImageCanvas.InvalidateSurface();
        }

        private void OnDeleteItemClicked(object sender, EventArgs e)
        {
            if (sender is Button btn && btn.BindingContext is Series item)
            {
                RemoveSeries(item);
                _seriesStorage.RemoveSeries(item);
                AnalysisLabel.Text = "";
            }
        }

        private void LoadCurrentImage()
        {
            OriginalBitmap?.Dispose();
            if (SelectedSeries == null || SelectedSeries.Images.Count == 0)
            {
                ImageCanvas.InvalidateSurface();
                OriginalBitmap = null;
                return;
            }

            CurrentImageIndex = Math.Clamp(CurrentImageIndex, 0, SelectedSeries.Images.Count - 1);
            var patch = SelectedSeries.GetPatchImage(Consts.PathStorageFolder, SelectedSeries.Images[CurrentImageIndex]);
            OriginalBitmap = SKBitmap.Decode(patch);
            ImageCanvas.InvalidateSurface();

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

            AnalysisLabel.Text = text;

            ImageSlider.Minimum = 0;
            ImageSlider.Maximum = SelectedSeries.Images.Count - 1;
            ImageSlider.Value = CurrentImageIndex;
        }

        private void LoadGroupedSeries(IEnumerable<Series> seriesList)
        {
            SeriesGroups.Clear();

            var grouped = seriesList
                .GroupBy(s => s.Created.Date)
                .OrderBy(g => g.Key);

            foreach (var g in grouped)
            {
                var group = new SeriesGroup(g.Key.ToString("yyyy-MM-dd"), g.OrderBy(s => s.Created).ToList());
                SeriesGroups.Add(group);
            }
        }

        private void AddNewSeries(Series newSeries)
        {
            string groupDate = newSeries.Created.Date.ToString("yyyy-MM-dd");

            var group = SeriesGroups.FirstOrDefault(g => g.Date == groupDate);

            if (group == null)
            {
                var newGroup = new SeriesGroup(groupDate, [newSeries]);
                SeriesGroups.Add(newGroup);
            }
            else
            {
                group.Add(newSeries);
                var sorted = group.OrderBy(s => s.Created).ToList();
                group.Clear();
                foreach (var s in sorted)
                    group.Add(s);
            }
        }

        private void RemoveSeries(Series seriesToRemove)
        {
            if (seriesToRemove == null)
                return;

            string groupDate = seriesToRemove.Created.Date.ToString("yyyy-MM-dd");
            var group = SeriesGroups.FirstOrDefault(g => g.Date == groupDate);

            if (group != null)
            {
                group.Remove(seriesToRemove);

                if (group.Count == 0)
                {
                    SeriesGroups.Remove(group);
                }
            }
        }


        private async Task<string?> ShowSaveFileDialogAsync()
        {
#if WINDOWS
            var picker = new FileSavePicker();

            // Нужно указать HWND владельца для WinUI MAUI
            var hwnd = WinRT.Interop.WindowNative.GetWindowHandle(Microsoft.Maui.Controls.Application.Current.Windows[0].Handler.PlatformView);
            WinRT.Interop.InitializeWithWindow.Initialize(picker, hwnd);

            picker.SuggestedStartLocation = PickerLocationId.DocumentsLibrary;
            picker.SuggestedFileName = $"export_{DateTime.Now:yyyyMMdd_HHmmss}";
            picker.FileTypeChoices.Add("CSV files", new List<string> { ".csv" });

            StorageFile file = await picker.PickSaveFileAsync();
            return file?.Path;
#else
    return null;
#endif
        }


        private async void OnExport(object sender, EventArgs e)
        {
            try
            {
                string csvPath;

                if (DeviceInfo.Platform == DevicePlatform.WinUI)
                {
                    csvPath = await ShowSaveFileDialogAsync();
                    if (string.IsNullOrEmpty(csvPath))
                        return; // пользователь отменил
                }
                else
                {
                    csvPath = Path.Combine(FileSystem.AppDataDirectory, $"export_{DateTime.Now:yyyyMMdd_HHmmss}.csv");
                }

                var csvLines = new List<string>
                {
                    "series_uid;probability_of_pathology;pathology;processing_status;time_of_processing;расшифровка класса;дата и время"
                };

                foreach (var group in SeriesGroups)
                {
                    foreach (var series in group)
                    {
                        string line = $"{series.Name};" +
                                      $"{(series.AIResult?.FirstModelAI?.Prob ?? 0):0.000};" +
                                      $"{series.AIResult?.FirstModelAI?.ClassIndex};" +
                                      $"{(series.State <= 1 ? "Success" : "Failure")};" +
                                      $"{(series.AIResult?.FirstModelAI?.Duration ?? 0):0.00};" +
                                      $"{(series.AIResult?.FirstModelAI?.RussianClassDescription)};" +
                                      $"{(series.Created)}";
                        csvLines.Add(line);
                    }
                }
                File.WriteAllLines(csvPath, csvLines, Encoding.UTF8);
                if (DeviceInfo.Platform != DevicePlatform.WinUI)
                {
                    await Share.Default.RequestAsync(new ShareFileRequest
                    {
                        Title = "Экспорт CSV",
                        File = new ShareFile(csvPath)
                    });
                }
            }
            catch (Exception ex)
            {
            }
        }

        private async void OnOpenStorageClicked(object sender, EventArgs e)
        {
            string folderPath = FileSystem.AppDataDirectory; // папка хранилища

            if (DeviceInfo.Platform == DevicePlatform.WinUI)
            {
#if WINDOWS
                try
                {
                    System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo
                    {
                        FileName = folderPath,
                        UseShellExecute = true,
                        Verb = "open"
                    });
                }
                catch (Exception ex)
                {
                    await DisplayAlert("Ошибка", $"Не удалось открыть папку: {ex.Message}", "OK");
                }
#endif
            }
            else
            {
                try
                {
                    var files = Directory.GetFiles(folderPath);
                    if (files.Length > 0)
                    {
                        await Share.Default.RequestAsync(new ShareMultipleFilesRequest
                        {
                            Title = "Файлы хранилища",
                            Files = files.Select(f => new ShareFile(f)).ToList()
                        });
                    }
                    else
                    {
                        await DisplayAlert("Файлы отсутствуют", "В хранилище пока нет файлов", "OK");
                    }
                }
                catch (Exception ex)
                {
                    await DisplayAlert("Ошибка", $"Не удалось показать файлы: {ex.Message}", "OK");
                }
            }
        }

        private void OnMenuClicked(object sender, EventArgs e)
        {
            if (this is FlyoutPage flyout)
                flyout.IsPresented = !flyout.IsPresented;
        }

    }
}
