class Microgrid:

    def __init__(self, zone, max_devices, air_temp_c):
        self.devices = []
        self.max_devices = max_devices
        self.air_temp_c = air_temp_c

    def supply(self, available_wh):
        for device in self.devices:
            if device.circuit == 'essential' and available_wh >= device.draw_wh:
                device.unmet_wh = max(0, device.unmet_wh - device.draw_wh)
                available_wh -= device.draw_wh
        return available_wh
