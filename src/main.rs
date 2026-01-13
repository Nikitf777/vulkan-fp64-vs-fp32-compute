mod helpers;

use benchmark::time;
use vulkano::VulkanLibrary;

use crate::helpers::{
	create_command_buffer, create_device_f32, create_device_f64, create_pipeline_f32,
	create_pipeline_f64, execute_multiple,
};
use std::thread;

const ITERATIONS: u32 = 100000;

fn main() {
	let library = unsafe { VulkanLibrary::new() }.unwrap();

	let (device_f32, queue_f32) = create_device_f32(library.clone());
	let (device_f64, queue_f64) = create_device_f64(library.clone());

	let properties_f32 = device_f32.physical_device().properties();
	let properties_f64 = device_f64.physical_device().properties();

	let buffer_size = properties_f32
		.max_buffer_size
		.min(properties_f64.max_buffer_size)
		.unwrap() as u32;

	let pipeline_f32 = create_pipeline_f32(device_f32.clone());
	let pipeline_f64 = create_pipeline_f64(device_f64.clone());

	let handle_f64 = thread::spawn(move || {
		(
			device_f64.clone(),
			queue_f64.clone(),
			pipeline_f64.clone(),
			create_command_buffer(
				device_f64.clone(),
				queue_f64.clone(),
				pipeline_f64,
				(0..buffer_size / 8).map(|n| n as f64),
			),
		)
	});

	let buffer_f32 = create_command_buffer(
		device_f32.clone(),
		queue_f32.clone(),
		pipeline_f32,
		(0..buffer_size / 4).map(|n| n as f32),
	);
	let (device_f64, queue_f64, _, buffer_f64) = handle_f64.join().unwrap();

	println!("Calculating f32");
	let (_, duration) = time!({
		execute_multiple(device_f32, queue_f32, buffer_f32, ITERATIONS);
	});
	println!("{}", duration.as_secs_f64());

	println!("Calculating f64");
	let (_, duration) = time!({
		execute_multiple(device_f64, queue_f64, buffer_f64, ITERATIONS);
	});
	println!("{}", duration.as_secs_f64());
}
