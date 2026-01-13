use std::{slice, sync::Arc};
use vulkano::{
	VulkanLibrary,
	buffer::{Buffer, BufferContents, BufferCreateInfo, BufferUsage},
	command_buffer::{
		AutoCommandBufferBuilder, CommandBufferUsage, PrimaryAutoCommandBuffer,
		allocator::StandardCommandBufferAllocator,
	},
	descriptor_set::{
		DescriptorBufferInfo, DescriptorSet, WriteDescriptorSet,
		allocator::StandardDescriptorSetAllocator,
	},
	device::{
		Device, DeviceCreateInfo, DeviceExtensions, DeviceFeatures, Queue, QueueCreateInfo,
		QueueFlags, physical::PhysicalDeviceType,
	},
	instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
	memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
	pipeline::{
		ComputePipeline, Pipeline, PipelineBindPoint, PipelineLayout,
		PipelineShaderStageCreateInfo, compute::ComputePipelineCreateInfo,
	},
	sync::{self, GpuFuture},
};

pub fn create_device(
	library: Arc<VulkanLibrary>,
	features: DeviceFeatures,
) -> (Arc<Device>, Arc<Queue>) {
	let instance = Instance::new(
		&library,
		&InstanceCreateInfo {
			flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
			..Default::default()
		},
	)
	.unwrap();

	let device_extensions = DeviceExtensions {
		khr_storage_buffer_storage_class: true,
		..DeviceExtensions::empty()
	};
	let (physical_device, queue_family_index) = instance
		.enumerate_physical_devices()
		.unwrap()
		.filter(|p| p.supported_extensions().contains(&device_extensions))
		.filter_map(|p| {
			p.queue_family_properties()
				.iter()
				.position(|q| q.queue_flags.intersects(QueueFlags::COMPUTE))
				.map(|i| (p, i as u32))
		})
		.min_by_key(|(p, _)| match p.properties().device_type {
			PhysicalDeviceType::DiscreteGpu => 0,
			PhysicalDeviceType::IntegratedGpu => 1,
			PhysicalDeviceType::VirtualGpu => 2,
			PhysicalDeviceType::Cpu => 3,
			PhysicalDeviceType::Other => 4,
			_ => 5,
		})
		.unwrap();

	let (device, mut queues) = Device::new(
		&physical_device,
		&DeviceCreateInfo {
			enabled_extensions: &device_extensions,
			enabled_features: &features,
			queue_create_infos: &[QueueCreateInfo {
				queue_family_index,
				..Default::default()
			}],
			..Default::default()
		},
	)
	.unwrap();

	let queue = queues.next().unwrap();

	(device, queue)
}

pub fn create_device_f32(library: Arc<VulkanLibrary>) -> (Arc<Device>, Arc<Queue>) {
	let features = DeviceFeatures::default();
	create_device(library, features)
}

pub fn create_device_f64(library: Arc<VulkanLibrary>) -> (Arc<Device>, Arc<Queue>) {
	let features = DeviceFeatures {
		shader_float64: true,
		..DeviceFeatures::empty()
	};
	create_device(library, features)
}

pub fn create_pipeline(
	device: Arc<Device>,
	load: &dyn Fn(
		&::std::sync::Arc<::vulkano::device::Device>,
	) -> ::std::result::Result<
		::std::sync::Arc<::vulkano::shader::ShaderModule>,
		::vulkano::Validated<::vulkano::VulkanError>,
	>,
) -> Arc<ComputePipeline> {
	let cs = load(&device).unwrap().entry_point("main").unwrap();
	let stage = PipelineShaderStageCreateInfo::new(&cs);
	let layout = PipelineLayout::from_stages(&device, slice::from_ref(&stage)).unwrap();

	ComputePipeline::new(
		&device,
		None,
		&ComputePipelineCreateInfo::new(stage, &layout),
	)
	.unwrap()
}

pub fn create_pipeline_f32(device: Arc<Device>) -> Arc<ComputePipeline> {
	{
		mod cs {
			vulkano_shaders::shader! {
				ty: "compute",
				src: r"
                         #version 450

                         layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

                         layout(set = 0, binding = 0) buffer Data {
                             float data[];
                         };

                         void main() {
                             uint idx = gl_GlobalInvocationID.x;
                             data[idx] *= float(0.5) * float(2.0) + float(1.0) / float(5.0) - float(0.2);
                         }
                     ",
			}
		}
		create_pipeline(device.clone(), &cs::load)
	}
}

pub fn create_pipeline_f64(device: Arc<Device>) -> Arc<ComputePipeline> {
	{
		mod cs {
			vulkano_shaders::shader! {
				ty: "compute",
				src: r"
                      #version 450

                      layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

                      layout(set = 0, binding = 0) buffer Data {
                          double data[];
                      };

                      void main() {
                          uint idx = gl_GlobalInvocationID.x;
                          data[idx] *= double(0.5) * double(2.0) + double(1.0) / double(5.0) - double(0.2);
                      }
                  ",
			}
		}
		create_pipeline(device.clone(), &cs::load)
	}
}

pub fn create_command_buffer<T, I>(
	device: Arc<Device>,
	queue: Arc<Queue>,
	pipeline: Arc<ComputePipeline>,
	iter: I,
) -> Arc<PrimaryAutoCommandBuffer>
where
	T: BufferContents,
	I: IntoIterator<Item = T>,
	I::IntoIter: ExactSizeIterator,
{
	let memory_allocator = Arc::new(StandardMemoryAllocator::new(&device, &Default::default()));
	let descriptor_set_allocator = Arc::new(StandardDescriptorSetAllocator::new(
		&device,
		&Default::default(),
	));
	let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
		&device,
		&Default::default(),
	));

	let data_buffer = Buffer::from_iter(
		&memory_allocator,
		&BufferCreateInfo {
			usage: BufferUsage::STORAGE_BUFFER,
			..Default::default()
		},
		&AllocationCreateInfo {
			memory_type_filter: MemoryTypeFilter::PREFER_DEVICE
				| MemoryTypeFilter::HOST_RANDOM_ACCESS,
			..Default::default()
		},
		iter,
	)
	.unwrap();

	let layout = &pipeline.layout().set_layouts()[0];
	let set = DescriptorSet::new(
		&descriptor_set_allocator,
		layout,
		&[WriteDescriptorSet::buffer(
			0,
			&DescriptorBufferInfo {
				buffer: Some(data_buffer.buffer()),
				..Default::default()
			},
		)],
		&[],
	)
	.unwrap();

	let mut builder = AutoCommandBufferBuilder::primary(
		command_buffer_allocator,
		queue.queue_family_index(),
		CommandBufferUsage::MultipleSubmit,
	)
	.unwrap();

	builder
		.bind_pipeline_compute(pipeline.clone())
		.unwrap()
		.bind_descriptor_sets(
			PipelineBindPoint::Compute,
			pipeline.layout().clone(),
			0,
			set,
		)
		.unwrap();

	unsafe { builder.dispatch([1024, 1, 1]) }.unwrap();

	builder.build().unwrap()
}

pub fn create_command_buffer_f32(
	device: Arc<Device>,
	queue: Arc<Queue>,
	size: u32,
) -> Arc<PrimaryAutoCommandBuffer> {
	let pipeline = create_pipeline_f32(device.clone());
	create_command_buffer(device, queue, pipeline, (0..size).map(|n| n as f32))
}

pub fn create_command_buffer_f64(
	device: Arc<Device>,
	queue: Arc<Queue>,
	size: u32,
) -> Arc<PrimaryAutoCommandBuffer> {
	let pipeline = create_pipeline_f64(device.clone());
	create_command_buffer(device, queue, pipeline, (0..size).map(|n| n as f64))
}

pub fn execute(
	device: Arc<Device>,
	queue: Arc<Queue>,
	command_buffer: Arc<PrimaryAutoCommandBuffer>,
) {
	let future = sync::now(device)
		.then_execute(queue, command_buffer)
		.unwrap()
		.then_signal_fence_and_flush()
		.unwrap();

	future.wait(None).unwrap();
}

pub fn execute_multiple(
	device: Arc<Device>,
	queue: Arc<Queue>,
	command_buffer: Arc<PrimaryAutoCommandBuffer>,
	iterations: u32,
) {
	for _ in 0..iterations {
		execute(device.clone(), queue.clone(), command_buffer.clone());
	}
}

pub fn execute_f32(library: Arc<VulkanLibrary>, buffer_size: u32) {
	let (device, queue) = create_device_f32(library);
	let command_buffer = create_command_buffer_f32(device.clone(), queue.clone(), buffer_size);
	execute(device, queue, command_buffer);
}

pub fn execute_f64(library: Arc<VulkanLibrary>, buffer_size: u32) {
	let (device, queue) = create_device_f64(library);
	let command_buffer = create_command_buffer_f64(device.clone(), queue.clone(), buffer_size);
	execute(device, queue, command_buffer);
}

pub fn execute_f32_multiple(library: Arc<VulkanLibrary>, buffer_size: u32, iterations: u32) {
	let (device, queue) = create_device_f32(library);
	let command_buffer = create_command_buffer_f32(device.clone(), queue.clone(), buffer_size);
	for _ in 0..iterations {
		execute(device.clone(), queue.clone(), command_buffer.clone());
	}
}

pub fn execute_f64_multiple(library: Arc<VulkanLibrary>, buffer_size: u32, iterations: u32) {
	let (device, queue) = create_device_f64(library);
	let command_buffer = create_command_buffer_f64(device.clone(), queue.clone(), buffer_size);
	for _ in 0..iterations {
		execute(device.clone(), queue.clone(), command_buffer.clone());
	}
}
