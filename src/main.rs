use anyhow::{bail, Context, Result};

use image::{imageops::FilterType, DynamicImage, ImageReader, Rgba};

use imageproc::drawing::draw_hollow_rect_mut;
use imageproc::rect::Rect;

use ndarray::{s, Array3, Array4, Ix3};

use ort::{
    inputs,
    session::{builder::GraphOptimizationLevel, Session, SessionOutputs},
    value::TensorRef,
};

use std::env;

const COCO_CLASSES: [&str; 80] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
];

#[derive(Debug, Clone)]
struct Detection {
    class_id: usize,
    score: f32,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
}

fn main() -> Result<()> {
    let img_path = env::args()
        .nth(1)
        .context("Usage: cargo run -- <PICTURE>. Example: cargo run -- test.jpg")?;

    let mut session = Session::builder()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .commit_from_file("models/yolov8n.onnx")?;
    println!("Model successfully loaded!");

    let img = ImageReader::open(&img_path)
        .with_context(|| format!("Image could not be opend: {}", img_path))?
        .decode()?;

    let resized = img.resize_exact(640, 640, FilterType::Nearest);

    let input_tensor = preprocess_image(&resized, 640, 640);

    let input = TensorRef::from_array_view(&input_tensor)?;

    let outputs: SessionOutputs = session.run(inputs!["images" => input])?;

    let output = outputs["output0"].try_extract_array::<f32>()?;

    let output = output.into_dimensionality::<Ix3>()?;
    let output: Array3<f32> = output.to_owned();

    let detections = decode_yolov8(&output, 0.5, 0.45)?;

    if detections.is_empty() {
        println!("No detection on confidence threshold.");
    } else {
        println!("Detections:");
        for det in &detections {
            let class_name = COCO_CLASSES
                .get(det.class_id)
                .unwrap_or(&"unknown");

            println!(
                "- {} ({:.2})  x1={:.1}, y1={:.1}, x2={:.1}, y2={:.1}",
                class_name, det.score, det.x1, det.y1, det.x2, det.y2
            );
        }
    }

    let mut draw_img = resized.to_rgba8();

    for det in &detections {
        let x1 = det.x1.clamp(0.0, 639.0) as i32;
        let y1 = det.y1.clamp(0.0, 639.0) as i32;
        let x2 = det.x2.clamp(0.0, 639.0) as i32;
        let y2 = det.y2.clamp(0.0, 639.0) as i32;

        let w = (x2 - x1).max(1) as u32;
        let h = (y2 - y1).max(1) as u32;

        let rect = Rect::at(x1, y1).of_size(w, h);
        draw_hollow_rect_mut(&mut draw_img, rect, Rgba([255, 0, 0, 255]));
    }

    let rgb_img = image::DynamicImage::ImageRgba8(draw_img).to_rgb8();

    rgb_img.save("output.jpg")?;
    println!("Result saved as output.jpg");

    Ok(())
}

fn preprocess_image(img: &DynamicImage, width: u32, height: u32) -> Array4<f32> {
    let img = img.to_rgb8();

    Array4::<f32>::from_shape_fn((1, 3, height as usize, width as usize), |(_, c, y, x)| {
        let pixel = img.get_pixel(x as u32, y as u32);
        pixel[c] as f32 / 255.0
    })
}

fn decode_yolov8(output: &Array3<f32>, conf_thres: f32, iou_thres: f32) -> Result<Vec<Detection>> {
    let (b, ch, n) = output.dim();

    if b != 1 || ch != 84 {
        bail!(
            "Uknown shape of YOLO output: {:?}, wanted feedback was: [1, 84, N]",
            output.dim()
        );
    }

    let mut dets = Vec::new();

    for i in 0..n {
        let x = output[[0, 0, i]];
        let y = output[[0, 1, i]];
        let w = output[[0, 2, i]];
        let h = output[[0, 3, i]];

        let class_scores = output.slice(s![0, 4.., i]);

        let (mut best_cls, mut best_score) = (0usize, 0.0);
        for (idx, &score) in class_scores.iter().enumerate() {
            if score > best_score {
                best_score = score;
                best_cls = idx;
            }
        }

        if best_score < conf_thres {
            continue;
        }

        let x1 = x - w / 2.0;
        let y1 = y - h / 2.0;
        let x2 = x + w / 2.0;
        let y2 = y + h / 2.0;

        dets.push(Detection {
            class_id: best_cls,
            score: best_score,
            x1,
            y1,
            x2,
            y2,
        });
    }

    Ok(non_max_suppression(dets, iou_thres))
}

fn non_max_suppression(dets: Vec<Detection>, iou_thres: f32) -> Vec<Detection> {
    let mut dets = dets;
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

    let mut result: Vec<Detection> = Vec::new();

    'outer: for det in dets {
        for kept in &result {
            if det.class_id == kept.class_id && iou(&det, kept) > iou_thres {
                continue 'outer;
            }
        }
        result.push(det);
    }

    result
}

fn iou(a: &Detection, b: &Detection) -> f32 {
    let x1 = a.x1.max(b.x1);
    let y1 = a.y1.max(b.y1);
    let x2 = a.x2.min(b.x2);
    let y2 = a.y2.min(b.y2);

    let inter_w = (x2 - x1).max(0.0);
    let inter_h = (y2 - y1).max(0.0);
    let inter_area = inter_w * inter_h;

    let area_a = (a.x2 - a.x1).max(0.0) * (a.y2 - a.y1).max(0.0);
    let area_b = (b.x2 - b.x1).max(0.0) *(b.y2 - b.y1).max(0.0);

    if area_a + area_b - inter_area <= 0.0{
        0.0 
    } else{
        inter_area / (area_a +area_b - inter_area)
    }
}