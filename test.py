from isaacsim import SimulationApp

# Headless run
simulation_app = SimulationApp({"headless": True})

# IMPORTANT: import Omniverse/Isaac modules AFTER SimulationApp starts
import carb
carb.log_info("Hello from Isaac Sim standalone!")

# Render one frame (or step physics, etc.)
simulation_app.update()

simulation_app.close()