using System;
using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using OpenCvSharp;
using OpenCvSharp.Dnn;
using OpenCvSharp.WpfExtensions;

namespace ChonmageCam
{
    public partial class MainWindow : System.Windows.Window
    {
        // キャプチャ & 処理
        private VideoCapture? _cap;
        private Net? _faceNet;               // ★ DNN 顔検出ネット
        private Mat? _chonmageRgba;          // 髷 PNG (RGBA)
        private DispatcherTimer? _timer;     // フレーム更新用
        private Mat? _lastFrameBgr;          // スナップショット用（BGR）

        // 調整用パラメータ（UIから変更）
        private double _chonmageScaleFactor = 1.30; // 髷の横幅 = 顔幅 * 倍率
        private int _yOffsetPx = 0;                 // 髷の上下オフセット（px）

        // DNN 検出のしきい値（必要なら UI に出してもOK）
        private float _confThreshold = 0.60f;       // スコアしきい値（0.5〜0.7で調整推奨）

        public MainWindow()
        {
            InitializeComponent();
            Status("準備中…");
        }

        private void BtnStart_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                // ★ 髷素材の読み込み
                string chonmagePath = "chonmage.png";
                if (!File.Exists(chonmagePath))
                {
                    Status($"髷画像が見つかりません: {chonmagePath}");
                    MessageBox.Show("chonmage.png を出力ディレクトリに配置してください（透過PNG 4ch）。");
                    return;
                }
                _chonmageRgba = Cv2.ImRead(chonmagePath, ImreadModes.Unchanged);
                if (_chonmageRgba.Empty() || _chonmageRgba.Channels() != 4)
                {
                    Status("chonmage.png は透過付き RGBA(4チャンネル) で用意してください。");
                    return;
                }

                // ★ DNN モデルのパス（OpenCV公式配布のファイル）
                string proto = "deploy.prototxt";
                string model = "res10_300x300_ssd_iter_140000.caffemodel";
                if (!File.Exists(proto) || !File.Exists(model))
                {
                    Status($"DNNモデルが見つかりません: {proto} / {model}");
                    MessageBox.Show("deploy.prototxt と res10_300x300_ssd_iter_140000.caffemodel を出力ディレクトリに配置してください。");
                    return;
                }

                // ★ DNN をロード（Caffe）
                _faceNet = CvDnn.ReadNetFromCaffe(proto, model);
                _faceNet.SetPreferableBackend(Backend.OPENCV);
                _faceNet.SetPreferableTarget(Target.CPU);

                // カメラ設定
                int w = ParseInt(CamWidthBox.Text, 1280);
                int h = ParseInt(CamHeightBox.Text, 720);

                _cap = new VideoCapture(0); // 0: 既定カメラ
                if (!_cap.IsOpened())
                {
                    Status("カメラが開けません。接続を確認してください。");
                    return;
                }
                _cap.FrameWidth = w;
                _cap.FrameHeight = h;

                // タイマーでフレーム更新（約30fps）
                _timer = new DispatcherTimer(DispatcherPriority.Render)
                {
                    Interval = TimeSpan.FromMilliseconds(33)
                };
                _timer.Tick += OnTick;
                _timer.Start();

                BtnStart.IsEnabled = false;
                BtnStop.IsEnabled = true;
                BtnSnap.IsEnabled = true;
                Status("開始（DNN SSD 顔検出）");
            }
            catch (Exception ex)
            {
                Status("エラー: " + ex.Message);
            }
        }

        private void BtnStop_Click(object sender, RoutedEventArgs e)
        {
            StopAll();
        }

        private void StopAll()
        {
            try
            {
                _timer?.Stop();
                _timer = null;

                _cap?.Release();
                _cap?.Dispose();
                _cap = null;

                // ★ DNN の破棄
                _faceNet?.Dispose();
                _faceNet = null;

                _chonmageRgba?.Dispose();
                _chonmageRgba = null;

                _lastFrameBgr?.Dispose();
                _lastFrameBgr = null;

                ImageView.Source = null;

                BtnStart.IsEnabled = true;
                BtnStop.IsEnabled = false;
                BtnSnap.IsEnabled = false;

                Status("停止しました。");
            }
            catch (Exception ex)
            {
                Status("停止時エラー: " + ex.Message);
            }
        }

        private void OnTick(object? sender, EventArgs e)
        {
            if (_cap == null || _faceNet == null || _chonmageRgba == null)
                return;

            using var frame = new Mat();
            _cap.Read(frame);
            if (frame.Empty())
                return;

            // ★ DNN 入力前処理（BGR, 300x300, mean subtraction）
            using var blob = CvDnn.BlobFromImage(
                image: frame,
                scaleFactor: 1.0,
                size: new OpenCvSharp.Size(300, 300),
                mean: new Scalar(104, 177, 123),
                swapRB: false,
                crop: false
            );

            _faceNet.SetInput(blob, "data");

            // ★ 推論（出力は [1,1,N,7]：image_id, class_id, score, x1, y1, x2, y2）
            using var detections = _faceNet.Forward("detection_out");

            int cols = frame.Cols;
            int rows = frame.Rows;
            int num = detections.Size(2);

            for (int i = 0; i < num; i++)
            {
                float score = detections.At<float>(0, 0, i, 2);
                if (score < _confThreshold) continue;

                int x1 = (int)(detections.At<float>(0, 0, i, 3) * cols);
                int y1 = (int)(detections.At<float>(0, 0, i, 4) * rows);
                int x2 = (int)(detections.At<float>(0, 0, i, 5) * cols);
                int y2 = (int)(detections.At<float>(0, 0, i, 6) * rows);

                x1 = Math.Clamp(x1, 0, cols - 1);
                y1 = Math.Clamp(y1, 0, rows - 1);
                x2 = Math.Clamp(x2, 0, cols - 1);
                y2 = Math.Clamp(y2, 0, rows - 1);
                if (x2 <= x1 || y2 <= y1) continue;

                var face = new OpenCvSharp.Rect(x1, y1, x2 - x1, y2 - y1);

                // ★ 髷の表示サイズを顔幅基準で決定
                int targetWidth = (int)(face.Width * _chonmageScaleFactor);
                if (targetWidth < 10) continue;

                double aspect = (double)_chonmageRgba.Rows / _chonmageRgba.Cols;
                int targetHeight = Math.Max(1, (int)(targetWidth * aspect));

                using var chonmageResized = new Mat();
                Cv2.Resize(_chonmageRgba, chonmageResized, new OpenCvSharp.Size(targetWidth, targetHeight), 0, 0, InterpolationFlags.Area);

                // 顔中心に合わせ、やや上へ配置
                int x = face.X + face.Width / 2 - targetWidth / 2;
                int y = face.Y - (int)(targetHeight * 0.90) + _yOffsetPx;

                OverlayRgbaOnBgr(frame, chonmageResized, x, y);
            }

            // スナップショット用に保持（BGR）
            _lastFrameBgr?.Dispose();
            _lastFrameBgr = frame.Clone();

            // WPF の Image に表示（BitmapSource に変換）
            ImageView.Source = frame.ToBitmapSource();
        }

        private void BtnSnap_Click(object sender, RoutedEventArgs e)
        {
            try
            {
                if (_lastFrameBgr == null || _lastFrameBgr.Empty())
                {
                    Status("保存するフレームがありません。");
                    return;
                }
                string name = $"snapshot_{DateTime.Now:yyyyMMdd_HHmmss}.png";
                Cv2.ImWrite(name, _lastFrameBgr);
                Status("保存: " + name);
            }
            catch (Exception ex)
            {
                Status("保存エラー: " + ex.Message);
            }
        }

        private void ScaleSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
        {
            _chonmageScaleFactor = e.NewValue;

            // ★ ヌルガード（初期化前発火対策）
            if (ScaleLabel != null)
            {
                ScaleLabel.Text = _chonmageScaleFactor.ToString("F2", CultureInfo.InvariantCulture);
            }
        }

        private void YOffsetSlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
        {
            _yOffsetPx = (int)e.NewValue;

            if (YOffsetLabel != null)
            {
                YOffsetLabel.Text = _yOffsetPx.ToString();
            }
        }

        private static int ParseInt(string text, int fallback)
        {
            if (int.TryParse(text, out int v)) return v;
            return fallback;
        }

        private static double ParseDouble(string text, double fallback)
        {
            if (double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out double v)) return v;
            if (double.TryParse(text, NumberStyles.Float, CultureInfo.CurrentCulture, out v)) return v;
            return fallback;
        }

        private void Status(string msg)
        {
            StatusBox.AppendText($"[{DateTime.Now:HH:mm:ss}] {msg}{Environment.NewLine}");
            StatusBox.ScrollToEnd();
        }

        /// <summary>
        /// 透過付き RGBA (overlay) を BGR (background) の (x,y) にアルファ合成。
        /// 画面外は自動クリップ。
        /// </summary>
        private static void OverlayRgbaOnBgr(Mat backgroundBgr, Mat overlayRgba, int x, int y)
        {
            int ow = overlayRgba.Cols;
            int oh = overlayRgba.Rows;

            // 画像外なら無視
            if (x >= backgroundBgr.Cols || y >= backgroundBgr.Rows || x + ow <= 0 || y + oh <= 0)
                return;

            // 背景ROI（画面内にクリップ）
            int bx0 = Math.Max(0, x);
            int by0 = Math.Max(0, y);
            int bx1 = Math.Min(backgroundBgr.Cols, x + ow);
            int by1 = Math.Min(backgroundBgr.Rows, y + oh);
            var roiRect = new OpenCvSharp.Rect(bx0, by0, bx1 - bx0, by1 - by0);

            // オーバーレイ側の対応領域
            int ox0 = bx0 - x;
            int oy0 = by0 - y;
            var overlayRect = new OpenCvSharp.Rect(ox0, oy0, roiRect.Width, roiRect.Height);

            using var bgRoi = new Mat(backgroundBgr, roiRect);
            using var ovRoi = new Mat(overlayRgba, overlayRect);

            // RGBA を分離（OpenCV は BGRA 順）
            Mat[] ovCh = Cv2.Split(ovRoi);
            using var ovBgr = new Mat();
            Cv2.Merge(new[] { ovCh[0], ovCh[1], ovCh[2] }, ovBgr);
            using var alpha = ovCh[3];

            // 型変換してアルファ合成
            using var alphaF = new Mat();
            alpha.ConvertTo(alphaF, MatType.CV_32FC1, 1.0 / 255.0);
            using var alphaF3 = new Mat();
            Cv2.CvtColor(alphaF, alphaF3, ColorConversionCodes.GRAY2BGR);

            using var bg32 = new Mat();
            using var ov32 = new Mat();
            using var fg = new Mat();
            using var bg = new Mat();
            using var out32 = new Mat();

            bgRoi.ConvertTo(bg32, MatType.CV_32FC3);
            ovBgr.ConvertTo(ov32, MatType.CV_32FC3);

            Cv2.Multiply(alphaF3, ov32, fg); // fg = alpha * overlay
            using var one = new Mat(alphaF3.Size(), MatType.CV_32FC3, new Scalar(1.0, 1.0, 1.0));
            using var invAlpha = new Mat();
            Cv2.Subtract(one, alphaF3, invAlpha);
            Cv2.Multiply(invAlpha, bg32, bg); // bg = (1 - alpha) * background

            Cv2.Add(fg, bg, out32);
            out32.ConvertTo(bgRoi, MatType.CV_8UC3);
        }

        protected override void OnClosed(EventArgs e)
        {
            base.OnClosed(e);
            StopAll();
        }
    }
}