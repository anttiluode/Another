class Enclosure:
    def __init__(self, species, max_animals, temp_c):
        self.residents = []
        self.max_animals = max_animals
        self.temp_c = temp_c

    def feed(self, meat_kg):
        for animal in self.residents:
            if animal.diet == "carnivore" and meat_kg >= animal.ration:
                animal.hunger = max(0, animal.hunger - animal.ration)
                meat_kg -= animal.ration
        return meat_kg
