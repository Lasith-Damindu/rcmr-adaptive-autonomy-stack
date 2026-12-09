# Getting Started

## Step 1 - Pick your vehicle!

To get started with RCMR platform, first pick your vehicle (hardware) you want to make.

![](images/nvrcmr_vs_3rdparty.png)

For details of NVIDIA-designed open-source RCMR platform hardware, check [Bill of Materials](bill_of_materials.md) page and [Hardware Setup](hardware_setup.md) page.

To find kits available from third parties, check [Third Party Kits](third_party_kits.md) page.

## Step 2 - Setup your RCMR platform

After you've decided which vehicle you want to build, you'll need to source the parts and follow the setup instructions. After that, you're ready to move on to the RCMR platform examples!

![RCMR platform Getting Started Steps](images/steps_nvrcmr_vs_3rdparty.png)

### Option 1 - DIY RCMR platform Kit

To get started with the DIY open-source RCMR platform, follow these steps.

1. Get the parts from the [bill of materials](bill_of_materials.md).

2. Follow the [hardware setup](hardware_setup.md)

3. Follow the [software setup](software_setup/sd_card.md)

### Option 2 - Third Party RCMR platform Kit

Third party RCMR platform kits may have different setup instructions from the DIY RCMR platform. To get started with a third party rcmr, we recommend referring to the third party kit's setup instructions for details on how to setup.

Check out the [Third Party Kits](third_party_kits.md) page for links and information related to third party kits.

## Step 3 - Follow the examples

RCMR platform comes with many examples to teach robotics and AI basics. These give you the experience you need to begin exploring your own applications with RCMR platform.

### Example 1 - Basic Motion

The [Basic Motion](examples/basic_motion.md) example teaches you how to program RCMR platform from your web browser with basic motor controls.

### Example 2 - Teleoperation

The [Teleoperation](examples/teleoperation.md) example teaches you how to stream live images from RCMR platform and control RCMR platform with a gamepad attached to your laptop.

### Example 3 - Collision Avoidance

The [Collision Avoidance](examples/collision_avoidance.md) example teaches you how to collect data and train a custom Image Classification model to enable RCMR platform to avoid collisions in a variety of scenarios. The method learned here can be extended to recognize arbitrary classes of image, which can be extended far beyond RCMR platform!

### Example 4 - Road Following

The [Road Following](examples/road_following.md) example teaches you how to collect data and train a custom Image Regression model to enable RCMR platform to follow a road. The method learned here can be extended to detect an arbitrary x, y coordinate in an image, which extends far beyond RCMR platform!

### Example 5 - Object Following

The [Object Following](examples/object_following.md) teaches you how to use a pre-trained object detection model for following an object, like a person, cup, or dog. The pre-trained network you'll learn to use here can be used for a variety of new AI projects.

## And more!

Take the examples, modify them, make RCMR platform do something new, or create an entirely new AI project of your own.  

If you do something cool with RCMR platform, [let us know!](https://forums.developer.nvidia.com/c/agx-autonomous-machines/jetson-embedded-systems/jetson-projects)

Happy using the RCMR platform :)
