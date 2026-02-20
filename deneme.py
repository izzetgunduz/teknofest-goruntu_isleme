import cv2
import numpy as np

def main():
    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    cap.set(cv2.CAP_PROP_AUTO_WB, 1)

    #Parlaklık dengeleyici
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # HSV Dönüşümü 
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v_dengeli = clahe.apply(v)
        hsv_dengeli = cv2.merge([h, s, v_dengeli])

        # Mavi Hedef
        lower_blue = np.array([90, 100, 40])
        upper_blue = np.array([150, 255, 255])
        mask_blue = cv2.inRange(hsv_dengeli, lower_blue, upper_blue)

        # Kırmızı Hedef 
        lower_red1 = np.array([0, 150, 40])
        upper_red1 = np.array([10, 255, 255])
        mask_red1 = cv2.inRange(hsv_dengeli, lower_red1, upper_red1)

        lower_red2 = np.array([170, 150, 40])
        upper_red2 = np.array([180, 255, 255])
        mask_red2 = cv2.inRange(hsv_dengeli, lower_red2, upper_red2)
        
        mask_red = mask_red1 + mask_red2

        # Gürültü temizleme
        kernel = np.ones((5, 5), np.uint8)
        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
        
        def sekil_ve_renk_bul(konturlar, renk_adi, cizim_rengi):
            for cnt in konturlar:
                alan = cv2.contourArea(cnt)
                if alan > 1000:
                    
                    cevre = cv2.arcLength(cnt, True)
                    
                    # Şekli düzleştir epsilon = çevrenin %4'ü
                    epsilon = 0.04 * cevre
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    
                    # 3. Köşe sayısını bul
                    kose_sayisi = len(approx)
                    
                    sekil_adi = ""
                    if kose_sayisi == 3:
                        sekil_adi = "Ucgen"
                    elif kose_sayisi == 4:
                        sekil_adi = "Kare"
                    elif kose_sayisi > 6:
                        sekil_adi = "Daire"
                    else:
                        continue 
                        
                    # Şeklin etrafına kutu çiz , şekli yaz
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), cizim_rengi, 2)

                    tam_metin = f"{renk_adi} {sekil_adi}"
                    cv2.putText(frame, tam_metin, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, cizim_rengi, 2)

        # Mavi bul ve işle
        contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        sekil_ve_renk_bul(contours_blue, "Mavi", (255, 0, 0))

        # Kırmızı bul ve işle
        contours_red, _ = cv2.findContours(mask_red, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        sekil_ve_renk_bul(contours_red, "Kirmizi", (0, 0, 255))

        # Ekrana yaz
        cv2.imshow("IHA - Renk ve Sekil Tespiti", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()